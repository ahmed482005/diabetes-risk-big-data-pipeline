import os
from pyspark.ml import PipelineModel
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType


def build_spark() -> SparkSession:
    temp_dir = os.path.expanduser("~/diabetes-pipeline/spark_temp")
    os.makedirs(temp_dir, exist_ok=True)

    return (
        SparkSession.builder.appName("DiabetesWindowedStreaming")
        .config("spark.driver.memory", "1024m")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.local.dir", temp_dir)
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )


def get_stream_schema() -> StructType:
    double_cols = [
        "HighBP",
        "HighChol",
        "CholCheck",
        "BMI",
        "Smoker",
        "Stroke",
        "HeartDiseaseorAttack",
        "PhysActivity",
        "Fruits",
        "Veggies",
        "HvyAlcoholConsump",
        "AnyHealthcare",
        "NoDocbcCost",
        "GenHlth",
        "MentHlth",
        "PhysHlth",
        "DiffWalk",
        "Sex",
        "Age",
        "Education",
        "Income",
    ]
    fields = [StructField(c, DoubleType(), True) for c in double_cols]
    fields.append(StructField("Diabetes_012", IntegerType(), True))
    fields.append(StructField("event_time", StringType(), True))
    return StructType(fields)


def main() -> None:
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    stream_dir = os.path.expanduser("~/diabetes-pipeline/data/stream_input")
    model_path = os.path.expanduser("~/diabetes-pipeline/models/diabetes_rf_model")
    out_dir = os.path.expanduser("~/diabetes-pipeline/data/stream_windows")
    checkpoint_dir = os.path.expanduser("~/diabetes-pipeline/data/stream_checkpoint")

    os.makedirs(stream_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    model = PipelineModel.load(model_path)
    schema = get_stream_schema()

    raw_stream = (
        spark.readStream.schema(schema)
        .option("maxFilesPerTrigger", 2)
        .json(stream_dir)
        .withColumn("event_ts", F.to_timestamp(F.col("event_time")))
        .filter(F.col("event_ts").isNotNull())
    )

    scored_stream = model.transform(raw_stream)

    windowed_summary = (
        scored_stream.withWatermark("event_ts", "30 seconds")
        .groupBy(
            F.window(F.col("event_ts"), "15 seconds").alias("time_window"),
            F.col("prediction").cast("int").alias("predicted_status"),
        )
        .agg(
            F.count("*").alias("event_count"),
            F.round(F.avg("BMI"), 2).alias("avg_bmi"),
        )
        .select(
            F.col("time_window.start").alias("window_start"),
            F.col("time_window.end").alias("window_end"),
            F.col("predicted_status"),
            F.col("event_count"),
            F.col("avg_bmi"),
        )
    )

    def write_batch(batch_df, batch_id: int) -> None:
        if batch_df.rdd.isEmpty():
            return
        print(f"\n--- Streaming Batch {batch_id} Window Summary ---")
        batch_df.orderBy("window_start", "predicted_status").show(truncate=False)
        batch_df.write.mode("append").parquet(out_dir)

    query = (
        windowed_summary.writeStream.outputMode("update")
        .foreachBatch(write_batch)
        .option("checkpointLocation", checkpoint_dir)
        .trigger(processingTime="5 seconds")
        .start()
    )

    query.awaitTermination(35)
    query.stop()
    spark.stop()
    print(f"\nStreaming window results written to: {out_dir}")


if __name__ == "__main__":
    main()
