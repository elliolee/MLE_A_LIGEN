import os
import glob
import pandas as pd
import pyspark
import pyspark.sql.functions as F
from pyspark.sql.functions import col
from pyspark.sql.types import StringType, IntegerType, FloatType, DateType
from datetime import datetime

def process_silver_table(snapshot_date_str, bronze_lms_directory, silver_loan_daily_directory, spark):
    """
    Processes the Bronze LMS loan daily data into the Silver layer.

    This function loads the snapshot-dated Bronze partition, enforces schema integrity, 
    and performs feature engineering to calculate Days Past Due (DPD) and Month On Book (MOB).

    Args:
        snapshot_date_str (str): The snapshot date to process (YYYY-MM-DD).
        bronze_lms_directory (str): Path to the Bronze LMS partition directory.
        silver_loan_daily_directory (str): Target path for the Silver table output.
        spark (pyspark.sql.SparkSession): The PySpark session instance.

    Returns:
        pyspark.sql.DataFrame: The Silver layer DataFrame.
    """
    
    # 1. Prepare Arguments and Load Data
    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d")
    
    # Construct the file path for the Bronze partition
    bronze_partition_name = "bronze_loan_daily_" + snapshot_date_str.replace('-','_') + '.csv'
    filepath = bronze_lms_directory + bronze_partition_name
    
    # Check if the bronze file exists before reading
    try:
        df = spark.read.csv(filepath, header=True, inferSchema=True)
        print('loaded from:', filepath, 'row count:', df.count())
    except Exception as e:
        print(f"Skipping Silver processing: Bronze file not found or failed to load for {snapshot_date_str}. Error: {e}")
        return spark.createDataFrame([], schema=None) # Return empty DataFrame

    # 2. Data Cleaning: Enforce Schema / Data Type
    column_type_map = {
        "loan_id": StringType(),
        "Customer_ID": StringType(),
        "loan_start_date": DateType(),
        "tenure": IntegerType(),
        "installment_num": IntegerType(),
        "loan_amt": FloatType(),
        "due_amt": FloatType(),
        "paid_amt": FloatType(),
        "overdue_amt": FloatType(),
        "balance": FloatType(),
        "snapshot_date": DateType(),
    }

    for column, new_type in column_type_map.items():
        # Ensure column exists before casting
        if column in df.columns:
            df = df.withColumn(column, col(column).cast(new_type))

    # 3. Augmentation: Feature Engineering

    # Calculate Month On Book (MOB)
    df = df.withColumn("mob", col("installment_num").cast(IntegerType()))

    # Calculate Days Past Due (DPD)
    # The current DPD logic is simplified for this assignment:
    # 1. Calculate the number of missed installments (ceiling of overdue_amt / due_amt)
    # 2. Estimate the 'first_missed_date' (simplified to snapshot_date minus missed months)
    # 3. Calculate DPD as the difference in days between snapshot_date and first_missed_date
    df = df.withColumn(
        "installments_missed", 
        F.ceil(col("overdue_amt") / col("due_amt")).cast(IntegerType())
    ).fillna(0, subset=["installments_missed"])
    
    # Calculate an estimated first missed payment date
    df = df.withColumn(
        "first_missed_date", 
        F.when(
            col("installments_missed") > 0, 
            F.add_months(col("snapshot_date"), -1 * col("installments_missed"))
        ).cast(DateType())
    )
    
    # Final DPD calculation (Days Past Due)
    df = df.withColumn(
        "dpd", 
        F.when(
            col("overdue_amt") > 0.0, 
            F.datediff(col("snapshot_date"), col("first_missed_date"))
        ).otherwise(0).cast(IntegerType())
    )
    
    # Select final columns for Silver Layer
    df = df.select(*column_type_map.keys(), "mob", "dpd")

    # 4. Save Silver Table
    # Save as Parquet, which is typically preferred for data lake storage
    silver_partition_name = "silver_loan_daily_" + snapshot_date_str.replace('-','_') + '.parquet'
    filepath = silver_loan_daily_directory + silver_partition_name
    
    df.write.mode("overwrite").parquet(filepath)
    print('saved to:', filepath)

    return df
