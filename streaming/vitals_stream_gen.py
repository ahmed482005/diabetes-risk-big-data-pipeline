import json
import os
import time
from datetime import datetime, timezone
from pyspark.sql import SparkSession


def build_spark() -> SparkSession:
    temp_dir = os.path.expanduser("~/diabetes-pipeline/spark_temp")
    os.makedirs(temp_dir, exist_ok=True)

    return (
        SparkSession.builder.appName("DiabetesVitalsStreamGen")
        .config("spark.driver.memory", "1024m")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.local.dir", temp_dir)
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )


def main() -> None:
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    clean_path = os.path.expanduser("~/diabetes-pipeline/data/clean/health_indicators.parquet")
    out_dir = os.path.expanduser("~/diabetes-pipeline/data/stream_input")
    os.makedirs(out_dir, exist_ok=True)

    df = spark.read.parquet(clean_path).limit(120)
    rows = [r.asDict() for r in df.collect()]
    spark.stop()

    batch_size = 15
    for idx in range(0, len(rows), batch_size):
        chunk = rows[idx : idx + batch_size]
        now_iso = datetime.now(timezone.utc).isoformat()
        records = []
        for item in chunk:
            rec = dict(item)
            rec.pop("bmi_category", None)
            rec["event_time"] = now_iso
            records.append(rec)

        batch_file = os.path.join(out_dir, f"vitals_batch_{int(time.time() * 1000)}_{idx}.json")
        tmp_file = batch_file + ".tmp"
        with open(tmp_file, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        os.replace(tmp_file, batch_file)
        print(f"Wrote {len(records)} events -> {os.path.basename(batch_file)}")
        time.sleep(3)


if __name__ == "__main__":
    main()
