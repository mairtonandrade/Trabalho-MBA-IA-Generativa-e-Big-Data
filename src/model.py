"""Predictive modeling module using PySpark MLlib."""

from __future__ import annotations

import argparse
import time

from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


DEFAULT_INPUT = "data/processed/yellow_tripdata_2023_01_clean.parquet"
DEFAULT_OUTPUT = "data/model/model_predictions.parquet"


def create_spark_session(app_name: str = "MBA-BigData-Modeling") -> SparkSession:
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.shuffle.partitions", "200")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )


def prepare_features(df):
    modeled = (
        df.withColumn("is_high_value_trip", F.when(F.col("total_amount") >= 25.0, 1).otherwise(0))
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
    return modeled


def train_and_evaluate(spark: SparkSession, input_path: str, output_path: str) -> None:
    base_df = spark.read.parquet(input_path)
    feature_df = prepare_features(base_df)

    index_vendor = StringIndexer(inputCol="vendorid_str", outputCol="vendorid_idx", handleInvalid="keep")
    index_payment = StringIndexer(inputCol="payment_type_str", outputCol="payment_type_idx", handleInvalid="keep")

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

    classifier = RandomForestClassifier(labelCol="is_high_value_trip", featuresCol="features", numTrees=40, maxDepth=8)

    pipeline = Pipeline(stages=[index_vendor, index_payment, assembler, classifier])

    train_df, test_df = feature_df.randomSplit([0.8, 0.2], seed=42)

    param_grid = ParamGridBuilder().addGrid(classifier.numTrees, [30, 40]).addGrid(classifier.maxDepth, [6, 8]).build()
    evaluator = MulticlassClassificationEvaluator(labelCol="is_high_value_trip", predictionCol="prediction", metricName="accuracy")
    tvs = TrainValidationSplit(
        estimator=pipeline,
        estimatorParamMaps=param_grid,
        evaluator=evaluator,
        trainRatio=0.8,
        seed=42,
    )

    start_train = time.perf_counter()
    model = tvs.fit(train_df)
    train_time = time.perf_counter() - start_train

    start_pred = time.perf_counter()
    predictions = model.transform(test_df)
    pred_time = time.perf_counter() - start_pred

    acc = evaluator.evaluate(predictions)
    precision_eval = MulticlassClassificationEvaluator(
        labelCol="is_high_value_trip", predictionCol="prediction", metricName="weightedPrecision"
    )
    recall_eval = MulticlassClassificationEvaluator(
        labelCol="is_high_value_trip", predictionCol="prediction", metricName="weightedRecall"
    )
    precision = precision_eval.evaluate(predictions)
    recall = recall_eval.evaluate(predictions)

    print("\n=== MODELAGEM PREDITIVA ===")
    print(f"Tempo de treino: {train_time:.2f}s")
    print(f"Tempo de inferencia: {pred_time:.2f}s")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")

    predictions_to_save = predictions.select(
        "is_high_value_trip",
        "prediction",
        vector_to_array("probability").getItem(1).alias("probabilidade_classe_1"),
    )
    predictions_to_save.write.mode("overwrite").parquet(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a PySpark classifier for high-value trips.")
    parser.add_argument("--input-path", default=DEFAULT_INPUT, help="Processed parquet path.")
    parser.add_argument("--output-path", default=DEFAULT_OUTPUT, help="Path to save predictions.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark_session = create_spark_session()
    try:
        train_and_evaluate(spark_session, args.input_path, args.output_path)
    finally:
        spark_session.stop()
