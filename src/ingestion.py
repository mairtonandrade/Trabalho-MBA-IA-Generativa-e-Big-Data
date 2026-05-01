"""Data ingestion module for large-scale NYC Taxi parquet data."""

from __future__ import annotations

import argparse
import time

from pyspark.sql import SparkSession


DEFAULT_INPUT = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-01.parquet"
DEFAULT_OUTPUT = "data/raw/yellow_tripdata_2023_01.parquet"


def create_spark_session(app_name: str = "MBA-BigData-Ingestion") -> SparkSession:
    """Create and return a SparkSession with sensible defaults."""
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.shuffle.partitions", "200")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )


def ingest_dataset(spark: SparkSession, input_path: str, output_path: str) -> None:
    """Read source parquet, inspect metadata, and persist raw layer."""
    start = time.perf_counter()
    df = spark.read.parquet(input_path)
    read_time = time.perf_counter() - start

    print("\n=== INGESTAO - SCHEMA ===")
    df.printSchema()

    count_start = time.perf_counter()
    total_rows = df.count()
    count_time = time.perf_counter() - count_start

    print(f"\nTotal de linhas: {total_rows:,}")
    print(f"Tempo de leitura: {read_time:.2f}s")
    print(f"Tempo de contagem: {count_time:.2f}s")

    write_start = time.perf_counter()
    df.write.mode("overwrite").parquet(output_path)
    write_time = time.perf_counter() - write_start
    print(f"Tempo de escrita da camada raw: {write_time:.2f}s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest NYC Taxi dataset with PySpark.")
    parser.add_argument("--input-path", default=DEFAULT_INPUT, help="Input parquet URL or path.")
    parser.add_argument("--output-path", default=DEFAULT_OUTPUT, help="Raw output path.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark_session = create_spark_session()
    try:
        ingest_dataset(spark_session, args.input_path, args.output_path)
    finally:
        spark_session.stop()
