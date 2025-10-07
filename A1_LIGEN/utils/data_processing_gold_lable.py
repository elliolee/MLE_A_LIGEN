import os
from pyspark.sql.functions import col, when

def build_label_store(spark):
    """
    Entry point for Gold Label Store construction.
    Loads Silver layer loan events, filters for MOB=6, defines binary label,
    and writes the result to Gold layer as Delta table.
    """
    silver_dir = "datamart/silver/"
    gold_dir = "datamart/gold/"

    # Load cleaned loan events table from Silver layer
    loan_events_path = os.path.join(silver_dir, "silver_loan_events")
    loan_events_df = spark.read.format("delta").load(loan_events_path)

    # Filter records where MOB (installment_num) == 6
    mob6_df = loan_events_df.filter(col("installment_num") == 6)

    # Define binary label: True if overdue_amt > 0, else False
    mob6_df = mob6_df.withColumn(
        "MOB_6_label",
        when(col("overdue_amt") > 0, True).otherwise(False)
    )

    # Select required columns for gold label store
    gold_label_df = mob6_df.select("loan_id", "Customer_ID", "MOB_6_label")

    # Write the gold label table to Delta Lake format
    gold_label_path = os.path.join(gold_dir, "gold_label_store")
    gold_label_df.write.format("delta").mode("overwrite").save(gold_label_path)

    print(f"Gold label store written: {gold_label_path}")