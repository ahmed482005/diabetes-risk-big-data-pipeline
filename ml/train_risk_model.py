import os
from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import SparkSession


def build_spark() -> SparkSession:
    temp_dir = os.path.expanduser("~/diabetes-pipeline/spark_temp")
    os.makedirs(temp_dir, exist_ok=True)

    return (
        SparkSession.builder.appName("DiabetesMultiClassML")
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
    model_path = os.path.expanduser("~/diabetes-pipeline/models/diabetes_rf_model")

    df = spark.read.parquet(clean_path)

    feature_cols = [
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

    # الاحتفاظ بالأعمدة الموجودة فعليًا في الداتاسيت لتجنب أي خطأ
    available_features = [c for c in feature_cols if c in df.columns]
    model_df = df.select(*(available_features + ["Diabetes_012"])).dropna()

    train_df, test_df = model_df.randomSplit([0.8, 0.2], seed=42)

    assembler = VectorAssembler(
        inputCols=available_features,
        outputCol="features",
        handleInvalid="skip",
    )

    rf = RandomForestClassifier(
        labelCol="Diabetes_012",
        featuresCol="features",
        numTrees=25,
        maxDepth=6,
        seed=42,
    )

    pipeline = Pipeline(stages=[assembler, rf])
    model = pipeline.fit(train_df)

    predictions = model.transform(test_df)

    acc_eval = MulticlassClassificationEvaluator(
        labelCol="Diabetes_012", predictionCol="prediction", metricName="accuracy"
    )
    f1_eval = MulticlassClassificationEvaluator(
        labelCol="Diabetes_012", predictionCol="prediction", metricName="f1"
    )
    prec_eval = MulticlassClassificationEvaluator(
        labelCol="Diabetes_012", predictionCol="prediction", metricName="weightedPrecision"
    )

    accuracy = acc_eval.evaluate(predictions)
    f1_score = f1_eval.evaluate(predictions)
    weighted_precision = prec_eval.evaluate(predictions)

    print(f"\nTrain count: {train_df.count()} | Test count: {test_df.count()}")
    print(f"Accuracy          : {accuracy:.4f}")
    print(f"Weighted F1       : {f1_score:.4f}")
    print(f"Weighted Precision: {weighted_precision:.4f}")

    model.write().overwrite().save(model_path)
    print(f"Saved model to: {model_path}")
    spark.stop()


if __name__ == "__main__":
    main()
