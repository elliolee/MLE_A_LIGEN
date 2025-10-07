import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import random
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import pprint
import pyspark
import pyspark.sql.functions as F
import argparse

from pyspark.sql.functions import col
from pyspark.sql.types import StringType, IntegerType, FloatType, DateType


def process_bronze_table(snapshot_date_str, bronze_directory, spark, csv_file_path):
    """
    Generic function to process raw data into the Bronze layer of the data lake.
    
    It loads a specified CSV file, filters data by the given snapshot date, 
    and saves the resulting data to the designated Bronze directory as a dated CSV partition.
    
    Args:
        snapshot_date_str (str): The snapshot date to process, format 'YYYY-MM-DD'.
        bronze_directory (str): The target Bronze directory path (e.g., 'datamart/bronze/lms/').
        spark (pyspark.sql.SparkSession): The PySpark session instance.
        csv_file_path (str): The path to the source CSV file (e.g., 'data/lms_loan_daily.csv').
        
    Returns:
        pyspark.sql.DataFrame: The filtered PySpark DataFrame for the snapshot date.
    """
    
    # Extract the data source name from the file path for logging
    data_source_name = os.path.basename(csv_file_path).replace('.csv', '')
    
    # 1. Load Data
    try:
        # Load data and infer schema (IRL: Ingest from backend source system)
        df = spark.read.csv(csv_file_path, header=True, inferSchema=True)
        
        # 2. Filter Data
        # Filter the DataFrame to include only records matching the target snapshot date.
        # Use F.date_format to ensure accurate comparison after schema inference.
        df = df.filter(F.date_format(col('snapshot_date'), 'yyyy-MM-dd') == snapshot_date_str)
        
        print(f"{snapshot_date_str} - {data_source_name} row count: {df.count()}")

    except Exception as e:
        print(f"Error loading or filtering data for {data_source_name} on {snapshot_date_str}: {e}")
        # Return an empty DataFrame with a placeholder schema if loading fails
        return spark.createDataFrame([], schema=df.schema if 'df' in locals() else None)

    # 3. Save Bronze Table to Data Lake
    
    # Clean table name by removing common prefixes (like 'features_' or 'lms_')
    table_name_parts = data_source_name.split('_')
    if table_name_parts[0] in ['features', 'lms']:
        table_name = '_'.join(table_name_parts[1:])
    else:
        table_name = data_source_name # Fallback
    
    # Construct the partition file name: e.g., 'bronze_attributes_2024_01_01.csv'
    partition_name = f"bronze_{table_name}_{snapshot_date_str.replace('-','_')}.csv"
    filepath = bronze_directory + partition_name
    
    # Convert PySpark DataFrame to Pandas DataFrame and save as CSV
    # (IRL: Connect to database/data lake storage to write)
    df.toPandas().to_csv(filepath, index=False)
    print('saved to:', filepath)

    return df
