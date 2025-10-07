import os
from datetime import timedelta
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, max as spark_max, min as spark_min, avg as spark_avg, sum as spark_sum, count as spark_count, to_date, datediff

def build_feature_store(spark):
    """
    Entry point for Gold Feature Store construction.
    Loads Silver layer tables, extracts features at MOB=0, applies temporal barrier,
    aggregates features, and writes the result to Gold layer as Delta table.
    """
    spark = SparkSession.builder \
        .appName("GoldFeatureStore") \
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
        .getOrCreate()

    silver_dir = "datamart/silver/"
    gold_dir = "datamart/gold/"

    # 1. Load Silver tables
    loan_events_df = spark.read.format("delta").load(os.path.join(silver_dir, "silver_loan_events"))
    financials_df = spark.read.format("delta").load(os.path.join(silver_dir, "silver_financials"))
    clickstream_df = spark.read.format("delta").load(os.path.join(silver_dir, "silver_clickstream"))
    attributes_df = spark.read.format("delta").load(os.path.join(silver_dir, "silver_attributes"))

    # 2. Baseline: Filter loans at MOB=0 (application time) and rename Customer_ID
    baseline_df = loan_events_df.filter(col("installment_num") == 0) \
        .select("loan_id", col("Customer_ID").alias("baseline_Customer_ID"), "loan_start_date")

    # 3. Feature Engineering with Temporal Barrier

    # --- Financials: aggregate features within 90 days before loan_start_date ---
    financials_df = financials_df.withColumn("snapshot_date", to_date(col("snapshot_date")))
    baseline_df = baseline_df.withColumn("loan_start_date", to_date(col("loan_start_date")))

    financials_join = financials_df.join(
        baseline_df,
        (financials_df.Customer_ID == baseline_df.baseline_Customer_ID) &
        (financials_df.snapshot_date <= baseline_df.loan_start_date) &
        (datediff(baseline_df.loan_start_date, financials_df.snapshot_date) <= 90),
        "inner"
    )

    financials_agg = financials_join.groupBy("loan_id").agg(
        spark_max("Annual_Income").alias("max_Annual_Income_90d"),
        spark_avg("Annual_Income").alias("avg_Annual_Income_90d"),
        spark_sum("Num_of_Loan").alias("sum_Num_of_Loan_90d"),
        spark_max("Credit_History_Age_Months").alias("max_Credit_History_Age_Months_90d"),
        spark_sum("Num_of_Delayed_Payment").alias("sum_Num_of_Delayed_Payment_90d")
    )

    # --- Clickstream: aggregate features within 30 days before loan_start_date ---
    clickstream_df = clickstream_df.withColumn("snapshot_date", to_date(col("snapshot_date")))
    clickstream_join = clickstream_df.join(
        baseline_df,
        (clickstream_df.Customer_ID == baseline_df.baseline_Customer_ID) &
        (clickstream_df.snapshot_date <= baseline_df.loan_start_date) &
        (datediff(baseline_df.loan_start_date, clickstream_df.snapshot_date) <= 30),
        "inner"
    )

    clickstream_agg = clickstream_join.groupBy("loan_id").agg(
        spark_count("*").alias("click_count_30d")
    )

    # --- Attributes: select the record closest to loan_start_date before or on that date ---
    # Only convert snapshot_date once before join
    attributes_df = attributes_df.withColumn("snapshot_date", to_date(col("snapshot_date")))
    attr_join = attributes_df.join(
        baseline_df,
        (attributes_df.Customer_ID == baseline_df.baseline_Customer_ID) &
        (attributes_df.snapshot_date <= baseline_df.loan_start_date),
        "inner"
    ).withColumn(
        "date_diff", datediff(baseline_df.loan_start_date, attributes_df.snapshot_date)
    )

    window = (
        attr_join.groupBy("loan_id")
        .agg(spark_min("date_diff").alias("min_date_diff"))
    )

    attr_final = attr_join.join(
        window,
        (attr_join.loan_id == window.loan_id) & (attr_join.date_diff == window.min_date_diff),
        "inner"
    ).drop(window.loan_id) \
    .select(
        "loan_id",
        "Customer_ID",
        "loan_start_date",
        "Age",
        "Occupation"
    )

    # 4. Merge all features into gold_feature_store
    gold_feature_df = baseline_df \
        .join(financials_agg, "loan_id", "left") \
        .join(clickstream_agg, "loan_id", "left") \
        .join(attr_final.select("loan_id", "Age", "Occupation"), "loan_id", "left")

    # 5. Write to Delta Lake
    gold_feature_path = os.path.join(gold_dir, "gold_feature_store")
    gold_feature_df.write.format("delta").mode("overwrite").save(gold_feature_path)
    print(f"Gold feature store written: {gold_feature_path}")

if __name__ == "__main__":
    spark = SparkSession.builder \
        .appName("GoldFeatureStore") \
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
        .getOrCreate()
    build_feature_store(spark)