import os
from pyspark.sql import SparkSession

def run_bronze(spark):
    """
    Entry point for Bronze layer ingestion.
    Reads raw CSV files and writes them as Delta tables in Delta Lake format.
    """
    data_dir = "data/"
    bronze_dir = "datamart/bronze/"
    ingest_bronze_tables(data_dir, bronze_dir, spark)

def ingest_bronze_tables(data_dir, bronze_dir, spark):
    """
    Ingest raw CSV files into the Bronze layer using Delta Lake format.
    - Reads four raw CSV files from the data directory.
    - Infers schema but does not enforce strict type conversion.
    - Writes each DataFrame as a Delta table to the Bronze directory.
    - All date fields are kept as raw strings.
    """

    # List of source files and their corresponding bronze subfolders
    sources = [
        ("feature_clickstream.csv", "bronze_clickstream"),
        ("features_attributes.csv", "bronze_attributes"),
        ("features_financials.csv", "bronze_financials"),
        ("lms_loan_daily.csv", "bronze_lms_loan_daily"),
    ]

    for filename, bronze_subfolder in sources:
        # Construct full file path
        csv_path = os.path.join(data_dir, filename)
        bronze_path = os.path.join(bronze_dir, bronze_subfolder)

        # Read CSV with inferred schema, but keep all columns as-is
        # Dates are kept as strings, and abnormal values are accepted
        df = spark.read.csv(csv_path, header=True, inferSchema=True)

        # Write DataFrame to Delta Lake format in the bronze directory
        # This provides ACID guarantees and schema evolution for downstream layers
        df.write.format("delta").mode("overwrite").save(bronze_path)

        print(f"Ingested {filename} to {bronze_path} as Delta table.")

    # ...existing code...