from __future__ import annotations

import time

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def main() -> None:
    spark = (
        SparkSession.builder.appName("MBA-BigData-RunAll")
        .config("spark.sql.shuffle.partitions", "200")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )

    input_path = "data/raw/yellow_tripdata_2023-01.parquet"
    print("=== ETAPA 1: INGESTAO ===")
    t0 = time.perf_counter()
    df = spark.read.parquet(input_path)
    read_time = time.perf_counter() - t0
    print(f"Tempo leitura: {read_time:.2f}s")
    print(f"Registros brutos: {df.count():,}")
    df.printSchema()

    print("\n=== ETAPA 1: TRATAMENTO ===")
    t1 = time.perf_counter()
    clean = (
        df.withColumnRenamed("VendorID", "vendorid")
        .withColumnRenamed("PULocationID", "pulocationid")
        .withColumnRenamed("DOLocationID", "dolocationid")
        .withColumnRenamed("RatecodeID", "ratecodeid")
        .dropna(subset=["tpep_pickup_datetime", "tpep_dropoff_datetime", "trip_distance", "total_amount"])
        .filter((F.col("trip_distance") > 0) & (F.col("total_amount") > 0))
        .dropDuplicates(
            [
                "vendorid",
                "tpep_pickup_datetime",
                "tpep_dropoff_datetime",
                "passenger_count",
                "trip_distance",
                "total_amount",
            ]
        )
        .withColumn(
            "trip_duration_minutes",
            (
                F.unix_timestamp(F.col("tpep_dropoff_datetime").cast("timestamp"))
                - F.unix_timestamp(F.col("tpep_pickup_datetime").cast("timestamp"))
            )
            / 60.0,
        )
        .filter(F.col("trip_duration_minutes") > 0)
        .cache()
    )
    print(f"Tempo limpeza: {time.perf_counter()-t1:.2f}s")
    print(f"Registros apos limpeza: {clean.count():,}")

    print("\n=== ETAPA 2: PERFORMANCE ===")
    simple_start = time.perf_counter()
    clean.select("total_amount").count()
    simple_time = time.perf_counter() - simple_start

    agg_start = time.perf_counter()
    (
        clean.withColumn("pickup_date", F.to_date("tpep_pickup_datetime"))
        .groupBy("pickup_date")
        .agg(F.sum("total_amount").alias("sales"))
        .count()
    )
    agg_time = time.perf_counter() - agg_start
    print(f"Tempo operacao simples (count): {simple_time:.2f}s")
    print(f"Tempo operacao agregada (groupBy): {agg_time:.2f}s")

    print("\n=== ETAPA 3: EDA ===")
    clean.select("trip_distance", "fare_amount", "tip_amount", "total_amount", "trip_duration_minutes").describe().show()

    sales_by_day = (
        clean.withColumn("pickup_date", F.to_date("tpep_pickup_datetime"))
        .groupBy("pickup_date")
        .agg(
            F.count("*").alias("rides"),
            F.avg("total_amount").alias("avg_ticket"),
            F.sum("total_amount").alias("total_sales"),
        )
        .orderBy("pickup_date")
    )
    print("Vendas por periodo (5 primeiras linhas):")
    sales_by_day.show(5, truncate=False)

    most_active_hours = (
        clean.withColumn("pickup_hour", F.hour("tpep_pickup_datetime"))
        .groupBy("pickup_hour")
        .agg(F.count("*").alias("rides"))
        .orderBy(F.desc("rides"))
    )
    print("Horas com maior atividade (top 5):")
    most_active_hours.show(5, truncate=False)

    print("\n=== ETAPA 4: MODELO PREDITIVO ===")
    model_df = (
        clean.withColumn("is_high_value_trip", F.when(F.col("total_amount") >= 25, 1).otherwise(0))
        .withColumn("vendorid_str", F.col("vendorid").cast("string"))
        .withColumn("payment_type_str", F.col("payment_type").cast("string"))
        .withColumn("pickup_hour", F.hour("tpep_pickup_datetime"))
        .select(
            "is_high_value_trip",
            "vendorid_str",
            "payment_type_str",
            "trip_distance",
            "passenger_count",
            "trip_duration_minutes",
            "pickup_hour",
            "tip_amount",
            "fare_amount",
        )
        .dropna()
    )

    idx_vendor = StringIndexer(inputCol="vendorid_str", outputCol="vendorid_idx", handleInvalid="keep")
    idx_payment = StringIndexer(inputCol="payment_type_str", outputCol="payment_type_idx", handleInvalid="keep")
    assembler = VectorAssembler(
        inputCols=[
            "vendorid_idx",
            "payment_type_idx",
            "trip_distance",
            "passenger_count",
            "trip_duration_minutes",
            "pickup_hour",
            "tip_amount",
            "fare_amount",
        ],
        outputCol="features",
    )
    lr = LogisticRegression(featuresCol="features", labelCol="is_high_value_trip", maxIter=30)
    pipeline = Pipeline(stages=[idx_vendor, idx_payment, assembler, lr])

    train, test = model_df.randomSplit([0.8, 0.2], seed=42)

    train_start = time.perf_counter()
    trained = pipeline.fit(train)
    train_time = time.perf_counter() - train_start

    pred_start = time.perf_counter()
    pred = trained.transform(test)
    pred_time = time.perf_counter() - pred_start

    acc = MulticlassClassificationEvaluator(
        labelCol="is_high_value_trip", predictionCol="prediction", metricName="accuracy"
    ).evaluate(pred)
    prec = MulticlassClassificationEvaluator(
        labelCol="is_high_value_trip", predictionCol="prediction", metricName="weightedPrecision"
    ).evaluate(pred)
    rec = MulticlassClassificationEvaluator(
        labelCol="is_high_value_trip", predictionCol="prediction", metricName="weightedRecall"
    ).evaluate(pred)

    print(f"Tempo treino: {train_time:.2f}s")
    print(f"Tempo inferencia: {pred_time:.2f}s")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")

    spark.stop()


if __name__ == "__main__":
    main()
