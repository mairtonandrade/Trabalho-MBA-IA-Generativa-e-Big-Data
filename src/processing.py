"""Data cleaning and transformation module."""

from __future__ import annotations

import argparse
import time

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, TimestampType


DEFAULT_INPUT = "data/raw/yellow_tripdata_2023_01.parquet"
DEFAULT_OUTPUT = "data/processed/yellow_tripdata_2023_01_clean.parquet"


def create_spark_session(app_name: str = "MBA-BigData-Processing") -> SparkSession:
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.shuffle.partitions", "200")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )


def standardize_column_names(df: DataFrame) -> DataFrame:
    for old_name in df.columns:
        new_name = old_name.strip().lower()
        df = df.withColumnRenamed(old_name, new_name)
    return df


def clean_data(df: DataFrame) -> DataFrame:
    df = standardize_column_names(df)

    df = (
        df.withColumn("vendorid", F.col("vendorid").cast(IntegerType()))
        .withColumn("passenger_count", F.col("passenger_count").cast(IntegerType()))
        .withColumn("trip_distance", F.col("trip_distance").cast(DoubleType()))
        .withColumn("fare_amount", F.col("fare_amount").cast(DoubleType()))
        .withColumn("tip_amount", F.col("tip_amount").cast(DoubleType()))
        .withColumn("total_amount", F.col("total_amount").cast(DoubleType()))
        .withColumn("tpep_pickup_datetime", F.col("tpep_pickup_datetime").cast(TimestampType()))
        .withColumn("tpep_dropoff_datetime", F.col("tpep_dropoff_datetime").cast(TimestampType()))
    )

    mandatory_columns = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "trip_distance", "total_amount"]
    df = df.dropna(subset=mandatory_columns)

    df = df.filter((F.col("trip_distance") > 0) & (F.col("total_amount") > 0))

    df = df.dropDuplicates(
        [
            "vendorid",
            "tpep_pickup_datetime",
            "tpep_dropoff_datetime",
            "passenger_count",
            "trip_distance",
            "total_amount",
        ]
    )

    df = df.withColumn(
        "trip_duration_minutes",
        (F.col("tpep_dropoff_datetime").cast("long") - F.col("tpep_pickup_datetime").cast("long")) / 60.0,
    )
    df = df.filter(F.col("trip_duration_minutes") > 0)
    return df


def run_processing(spark: SparkSession, input_path: str, output_path: str) -> None:
    start = time.perf_counter()
    raw_df = spark.read.parquet(input_path)
    read_time = time.perf_counter() - start

    clean_start = time.perf_counter()
    clean_df = clean_data(raw_df)
    clean_time = time.perf_counter() - clean_start

    count_start = time.perf_counter()
    row_count = clean_df.count()
    count_time = time.perf_counter() - count_start

    write_start = time.perf_counter()
    clean_df.write.mode("overwrite").parquet(output_path)
    write_time = time.perf_counter() - write_start

    print("\n=== PROCESSAMENTO CONCLUIDO ===")
    print(f"Tempo de leitura: {read_time:.2f}s")
    print(f"Tempo de limpeza: {clean_time:.2f}s")
    print(f"Tempo de contagem: {count_time:.2f}s")
    print(f"Tempo de escrita: {write_time:.2f}s")
    print(f"Registros finais: {row_count:,}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Process and clean NYC Taxi data.")
    parser.add_argument("--input-path", default=DEFAULT_INPUT, help="Input raw parquet path.")
    parser.add_argument("--output-path", default=DEFAULT_OUTPUT, help="Processed parquet path.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark_session = create_spark_session()
    try:
        run_processing(spark_session, args.input_path, args.output_path)
    finally:
        spark_session.stop()
