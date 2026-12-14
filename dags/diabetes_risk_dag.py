from datetime import datetime, timedelta
from airflow import DAG
from airflow.providers.standard.operators.bash import BashOperator

PROJECT_DIR = "/home/shazanader/diabetes-pipeline"
VENV_PYTHON = "/home/shazanader/big-data-pipeline/venv/bin/python"
SPARK_ENV = (
    f"export SPARK_LOCAL_IP=127.0.0.1 "
    f"SPARK_LOCAL_DIRS={PROJECT_DIR}/spark_temp "
    f"&& rm -rf {PROJECT_DIR}/spark_temp/*"
)

default_args = {
    "owner": "shaza",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
}

with DAG(
    dag_id="diabetes_risk_pipeline",
    default_args=default_args,
    description="End-to-end Spark SQL, Multi-class ML, and Windowed Structured Streaming for BRFSS Diabetes Indicators",
    schedule=None,
    start_date=datetime(2026, 12, 1),
    catchup=False,
    max_active_runs=1,
    max_active_tasks=1,
    tags=["spark", "ml", "streaming", "healthcare"],
) as dag:

    etl_task = BashOperator(
        task_id="etl_health_indicators",
        bash_command=f"cd {PROJECT_DIR} && {SPARK_ENV} && {VENV_PYTHON} etl/health_etl.py",
    )

    ml_task = BashOperator(
        task_id="train_diabetes_classifier",
        bash_command=f"cd {PROJECT_DIR} && {SPARK_ENV} && {VENV_PYTHON} ml/train_risk_model.py",
    )

    streaming_task = BashOperator(
        task_id="run_windowed_risk_stream",
        bash_command=(
            f"cd {PROJECT_DIR} && {SPARK_ENV} "
            f"&& rm -rf {PROJECT_DIR}/data/stream_input/* {PROJECT_DIR}/data/stream_windows/* {PROJECT_DIR}/data/stream_checkpoint/* "
            f"&& {VENV_PYTHON} streaming/vitals_stream_gen.py & "
            f"GEN_PID=$!; "
            f"{VENV_PYTHON} streaming/window_risk_monitor.py; "
            f"EXIT_CODE=$?; "
            f"kill $GEN_PID 2>/dev/null || true; "
            f"exit $EXIT_CODE"
        ),
    )

    etl_task >> ml_task >> streaming_task
