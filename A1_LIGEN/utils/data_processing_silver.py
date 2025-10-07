import os
import re
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, regexp_replace, trim, lower, split, when, udf, regexp_extract, coalesce, lit
from pyspark.sql.types import IntegerType, FloatType, ArrayType, StringType, DateType

def run_silver(spark):
    """
    Entry point for Silver layer processing.
    Loads Bronze Delta tables, applies schema enforcement and data cleaning,
    then writes cleaned tables to Silver layer as Delta tables.
    """
    bronze_dir = "datamart/bronze/"
    silver_dir = "datamart/silver/"

    # Load Bronze Delta tables
    bronze_tables = {
        "clickstream": "bronze_clickstream",
        "attributes": "bronze_attributes",
        "financials": "bronze_financials",
        "loan_events": "bronze_lms_loan_daily"
    }

    dfs = {}
    for key, folder in bronze_tables.items():
        path = os.path.join(bronze_dir, folder)
        dfs[key] = spark.read.format("delta").load(path)

    # Schema enforcement maps
    financials_schema = {
        "Customer_ID": StringType(),
        "Annual_Income": FloatType(),
        "Num_of_Loan": FloatType(),
        "Num_of_Delayed_Payment": FloatType(),
        "Credit_History_Age": StringType(),
        "Type_of_Loan": StringType(),
    }
    attributes_schema = {
        "Customer_ID": StringType(),
        "Age": IntegerType(),
        "Occupation": StringType(),
    }
    loan_events_schema = {
        "Customer_ID": StringType(),
        "loan_start_date": StringType(),
        "snapshot_date": StringType(),
        "installment_num": IntegerType(),
        "Delay_from_due_date": IntegerType(),  # Add explicit schema for this field
    }

    # Data cleaning and quality management
    dfs["financials"] = enforce_schema(dfs["financials"], financials_schema)
    dfs["financials"] = clean_financials(dfs["financials"])

    dfs["attributes"] = enforce_schema(dfs["attributes"], attributes_schema)
    dfs["attributes"] = clean_attributes(dfs["attributes"])

    dfs["loan_events"] = enforce_schema(dfs["loan_events"], loan_events_schema)
    dfs["loan_events"] = clean_loan_events(dfs["loan_events"])

    # Clickstream: only enforce schema for Customer_ID and snapshot_date
    clickstream_schema = {
        "Customer_ID": StringType(),
        "snapshot_date": StringType(),
    }
    dfs["clickstream"] = enforce_schema(dfs["clickstream"], clickstream_schema)

    # Write cleaned Silver tables to Delta Lake
    silver_tables = {
        "silver_clickstream": dfs["clickstream"],
        "silver_attributes": dfs["attributes"],
        "silver_financials": dfs["financials"],
        "silver_loan_events": dfs["loan_events"]
    }

    for name, df in silver_tables.items():
        out_path = os.path.join(silver_dir, name)
        df.write.format("delta").mode("overwrite").save(out_path)
        print(f"Silver table written: {out_path}")

def parse_credit_history_age(age_str):
    """
    Parse 'X Years and Y Months' to total months as integer.
    Handles various formats and edge cases.
    """
    if age_str is None or age_str == "":
        return None
    
    # Convert to string and normalize
    age_str = str(age_str).strip()
    
    # Pattern for "X Years and Y Months"
    match = re.match(r"(\d+)\s*Years?\s*and\s*(\d+)\s*Months?", age_str, re.IGNORECASE)
    if match:
        years = int(match.group(1))
        months = int(match.group(2))
        return years * 12 + months
    
    # Pattern for only years "X Years"
    match = re.match(r"(\d+)\s*Years?", age_str, re.IGNORECASE)
    if match:
        years = int(match.group(1))
        return years * 12
    
    # Pattern for only months "X Months"
    match = re.match(r"(\d+)\s*Months?", age_str, re.IGNORECASE)
    if match:
        months = int(match.group(1))
        return months
    
    # If no pattern matches, return None
    return None

parse_credit_history_udf = udf(parse_credit_history_age, IntegerType())

def clean_financials(df):
    """
    Clean and standardize financial fields.
    """
    # Remove non-numeric characters and cast to float/integer
    num_fields = ["Annual_Income", "Num_of_Loan", "Num_of_Delayed_Payment"]
    for field in num_fields:
        df = df.withColumn(field, regexp_replace(col(field), r"[^0-9.]", ""))
        df = df.withColumn(field, when(col(field) == "", None).otherwise(col(field).cast(FloatType())))

    # Parse Credit_History_Age to total months with improved error handling
    df = df.withColumn("Credit_History_Age_Months", parse_credit_history_udf(col("Credit_History_Age")))
    
    # Replace the original Credit_History_Age column with the converted numeric value
    # This ensures the Credit_History_Age field becomes numeric type instead of object
    df = df.withColumn("Credit_History_Age", 
                      coalesce(col("Credit_History_Age_Months").cast(IntegerType()), lit(None)))

    # Convert Type_of_Loan to array
    df = df.withColumn("Type_of_Loan", split(col("Type_of_Loan"), ",\s*"))

    return df

def clean_attributes(df):
    """
    Clean and standardize customer attributes.
    """
    # Remove SSN field
    if "SSN" in df.columns:
        df = df.drop("SSN")

    # Age quality check: keep only ages between 18 and 100
    df = df.withColumn("Age", when((col("Age") >= 18) & (col("Age") <= 100), col("Age")).otherwise(None))

    # Standardize Occupation field
    if "Occupation" in df.columns:
        df = df.withColumn("Occupation", lower(trim(col("Occupation"))))

    return df

def clean_loan_events(df):
    """
    Standardize loan event data and fix Delay_from_due_date type issues.
    """
    # Fix Delay_from_due_date field type explicitly
    # Ensure it's properly cast to Integer type in Silver layer
    if "Delay_from_due_date" in df.columns:
        # Clean any potential non-numeric characters and convert to integer
        df = df.withColumn("Delay_from_due_date", 
                          regexp_replace(col("Delay_from_due_date"), r"[^0-9-]", ""))
        df = df.withColumn("Delay_from_due_date", 
                          when(col("Delay_from_due_date") == "", None)
                          .otherwise(col("Delay_from_due_date").cast(IntegerType())))
    
    # Convert date fields to DateType
    for date_field in ["loan_start_date", "snapshot_date"]:
        if date_field in df.columns:
            df = df.withColumn(date_field, col(date_field).cast(DateType()))

    # Add/validate MOB field
    if "installment_num" in df.columns:
        df = df.withColumn("MOB", col("installment_num").cast(IntegerType()))
    elif "loan_start_date" in df.columns and "snapshot_date" in df.columns:
        df = df.withColumn("MOB", 
            (col("snapshot_date").cast("long") - col("loan_start_date").cast("long")) / 30
        )

    return df

def enforce_schema(df, schema_map):
    """
    Enforce strict schema for key fields.
    """
    for field, dtype in schema_map.items():
        if field in df.columns:
            df = df.withColumn(field, col(field).cast(dtype))
    return df

def main():
    spark = SparkSession.builder \
        .appName("SilverLayerProcessing") \
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
        .getOrCreate()

    run_silver(spark)
    spark.stop()

if __name__ == "__main__":
    main()