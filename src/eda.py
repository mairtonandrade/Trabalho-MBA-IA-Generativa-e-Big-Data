"""Exploratory Data Analysis module for large-scale taxi data."""

from __future__ import annotations

import argparse
import os
import time

import matplotlib.pyplot as plt
import seaborn as sns
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


DEFAULT_INPUT = "data/processed/yellow_tripdata_2023_01_clean.parquet"
DEFAULT_OUTPUT_DIR = "data/analytics"
DEFAULT_PLOTS_DIR = "data/plots"


def create_spark_session(app_name: str = "MBA-BigData-EDA") -> SparkSession:
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.shuffle.partitions", "200")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )


def run_eda(input_path: str, output_dir: str, plots_dir: str) -> None:
    spark = create_spark_session()
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    try:
        df = spark.read.parquet(input_path).cache()
        start = time.perf_counter()
        total_records = df.count()
        elapsed_count = time.perf_counter() - start
        print(f"Contagem total: {total_records:,} | Tempo: {elapsed_count:.2f}s")

        print("\nEstatisticas descritivas:")
        df.select("trip_distance", "fare_amount", "tip_amount", "total_amount", "trip_duration_minutes").describe().show()

        df = df.withColumn("pickup_date", F.to_date("tpep_pickup_datetime"))
        sales_by_day = (
            df.groupBy("pickup_date")
            .agg(
                F.count("*").alias("rides"),
                F.avg("total_amount").alias("avg_ticket"),
                F.sum("total_amount").alias("total_sales"),
            )
            .orderBy("pickup_date")
        )
        sales_by_day.write.mode("overwrite").parquet(f"{output_dir}/sales_by_day.parquet")

        most_active_hours = (
            df.withColumn("pickup_hour", F.hour("tpep_pickup_datetime"))
            .groupBy("pickup_hour")
            .agg(F.count("*").alias("rides"))
            .orderBy("pickup_hour")
        )
        most_active_hours.write.mode("overwrite").parquet(f"{output_dir}/rides_by_hour.parquet")

        clients_proxy = (
            df.groupBy("pulocationid")
            .agg(F.count("*").alias("total_trips"), F.avg("total_amount").alias("avg_spend"))
            .orderBy(F.desc("total_trips"))
            .limit(20)
        )
        clients_proxy.write.mode("overwrite").parquet(f"{output_dir}/most_active_zones.parquet")

        pandas_sales = sales_by_day.toPandas()
        plt.figure(figsize=(12, 5))
        sns.lineplot(data=pandas_sales, x="pickup_date", y="total_sales")
        plt.title("Vendas Totais por Dia")
        plt.xlabel("Data")
        plt.ylabel("Total de vendas")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f"{plots_dir}/vendas_por_periodo.png")
        plt.close()

        pandas_hours = most_active_hours.toPandas()
        plt.figure(figsize=(10, 5))
        sns.barplot(data=pandas_hours, x="pickup_hour", y="rides", color="#4f81bd")
        plt.title("Corridas por Hora")
        plt.xlabel("Hora")
        plt.ylabel("Quantidade de corridas")
        plt.tight_layout()
        plt.savefig(f"{plots_dir}/distribuicao_corridas_hora.png")
        plt.close()
    finally:
        spark.stop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EDA on processed taxi data.")
    parser.add_argument("--input-path", default=DEFAULT_INPUT, help="Processed parquet path.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Path to save aggregated outputs.")
    parser.add_argument("--plots-dir", default=DEFAULT_PLOTS_DIR, help="Path to save plot images.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_eda(args.input_path, args.output_dir, args.plots_dir)
