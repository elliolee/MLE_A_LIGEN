import os
from pyspark.sql import SparkSession

# Import pipeline modules
import utils.data_processing_bronze as bronze
import utils.data_processing_silver as silver
import utils.data_processing_gold_lable as gold_label
import utils.data_processing_gold_feature as gold_feature

def create_spark_session():
    """
    Create and configure SparkSession with Delta Lake support.
    """
    spark = SparkSession.builder \
        .appName("DataPipeline") \
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    print("SparkSession initialized with Delta Lake support.")
    return spark

def main():
    # 1. Initialization
    spark = create_spark_session()
    print("Pipeline started.")

    # 2. Bronze Layer
    print("Running Bronze layer ingestion...")
    bronze.run_bronze(spark)
    print("Bronze layer completed.")

    # 3. Silver Layer
    print("Running Silver layer processing...")
    silver.run_silver(spark)
    print("Silver layer completed.")

    # 4A. Gold Label Store
    print("Building Gold Label Store...")
    gold_label.build_label_store(spark)
    print("Gold Label Store completed.")

    # 4B. Gold Feature Store
    print("Building Gold Feature Store...")
    gold_feature.build_feature_store(spark)
    print("Gold Feature Store completed.")

    # 5. Finish and cleanup
    spark.stop()
    print("Pipeline executed successfully.")

if __name__ == "__main__":
    main()