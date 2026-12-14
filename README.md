# Diabetes Health Risk Big Data Pipeline

End-to-end Big Data pipeline built with **Apache Spark** (Spark SQL, Spark MLlib, Structured Streaming) and **Apache Airflow** on the **BRFSS 2015 Diabetes Health Indicators** dataset (`diabetes_012_health_indicators_BRFSS2015.csv`) for multi-class diabetes risk classification (`0`: No Diabetes, `1`: Prediabetes, `2`: Diabetes).

## Pipeline Stages
- **Batch ETL (`etl/health_etl.py`):** Cleans BRFSS 2015 records, adds `bmi_category`, runs Spark SQL aggregations, and writes Parquet to `data/clean/health_indicators.parquet`.
- **Multi-Class ML (`ml/train_risk_model.py`):** Trains a `RandomForestClassifier` pipeline (80/20 split), evaluates `Accuracy` (`0.8273`), `Weighted F1` (`0.7568`), and `Weighted Precision` (`0.7833`), and saves the model to `models/diabetes_rf_model`.
- **Windowed Streaming (`streaming/vitals_stream_gen.py` & `streaming/window_risk_monitor.py`):** Streams health batches into `data/stream_input`, scores them with the saved model, aggregates over **15-second windows** (`withWatermark` + `window`), and writes via `foreachBatch` to `data/stream_windows`.
- **Orchestration (`dags/diabetes_risk_dag.py`):** Defines DAG `diabetes_risk_pipeline` (`etl_health_indicators >> train_diabetes_classifier >> run_windowed_risk_stream`).

## WSL Resource Tuning (`3.5 GiB` RAM)
- `spark.driver.memory=1024m`
- `spark.sql.shuffle.partitions=4`
- `SPARK_LOCAL_IP=127.0.0.1`
- Cleans `spark_temp/` between runs
