import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def build_spark() -> SparkSession:
    temp_dir = os.path.expanduser("~/diabetes-pipeline/spark_temp")
    os.makedirs(temp_dir, exist_ok=True)

    return (
        SparkSession.builder.appName("DiabetesHealthBatchETL")
        .config("spark.driver.memory", "1024m")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.local.dir", temp_dir)
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )


def main() -> None:
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    raw_path = os.path.expanduser(
        "~/diabetes-pipeline/data/raw/diabetes_012_health_indicators_BRFSS2015.csv"
    )
    clean_path = os.path.expanduser("~/diabetes-pipeline/data/clean/health_indicators.parquet")

    raw_df = spark.read.csv(raw_path, header=True, inferSchema=True)

    clean_df = (
        raw_df.dropna(subset=["Diabetes_012", "BMI", "Age", "HighBP", "HighChol"])
        .filter((F.col("BMI") >= 10.0) & (F.col("BMI") <= 85.0))
        .filter(F.col("Diabetes_012").isin([0.0, 1.0, 2.0]))
        .withColumn("Diabetes_012", F.col("Diabetes_012").cast("int"))
        .withColumn(
            "bmi_category",
            F.when(F.col("BMI") < 18.5, "Underweight")
            .when(F.col("BMI") < 25.0, "Normal")
            .when(F.col("BMI") < 30.0, "Overweight")
            .otherwise("Obese"),
        )
        .dropDuplicates()
    )

    clean_df.createOrReplaceTempView("health_records")

    print("\n--- 1. Distribution by Diabetes Status (0=None, 1=Prediabetes, 2=Diabetes) ---")
    spark.sql(
        """
        SELECT
            Diabetes_012 AS status_code,
            COUNT(*) AS total_records,
            ROUND(AVG(BMI), 2) AS avg_bmi,
            ROUND(AVG(HighBP) * 100, 2) AS high_bp_pct,
            ROUND(AVG(HighChol) * 100, 2) AS high_chol_pct
        FROM health_records
        GROUP BY Diabetes_012
        ORDER BY status_code
        """
    ).show(truncate=False)

    print("\n--- 2. Risk Profile by BMI Category ---")
    spark.sql(
        """
        SELECT
            bmi_category,
            COUNT(*) AS total_records,
            ROUND(SUM(CASE WHEN Diabetes_012 = 2 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS diabetic_pct,
            ROUND(SUM(CASE WHEN Diabetes_012 = 1 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS prediabetic_pct
        FROM health_records
        GROUP BY bmi_category
        ORDER BY diabetic_pct DESC
        """
    ).show(truncate=False)

    clean_df.write.mode("overwrite").parquet(clean_path)
    print(f"\nSaved cleaned dataset to: {clean_path}")
    spark.stop()


if __name__ == "__main__":
    main()
