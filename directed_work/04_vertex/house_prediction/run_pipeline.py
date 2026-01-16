import os

from google.cloud import aiplatform
from kfp.v2 import compiler
from kfp.v2.dsl import pipeline

from src.data_ingestion import data_ingestion
from src.evaluation import evaluation
from src.preprocessing import preprocessing
from src.training import training

PROJECT_ID = os.environ.get("PROJECT_ID", "ml-pipeline-484413")
LOCATION = os.environ.get("LOCATION", "us-central1")
BUCKET_NAME = os.environ.get("BUCKET_NAME", "housingdevops-us")
PIPELINE_ROOT_FOLDER = os.environ.get("PIPELINE_ROOT_FOLDER", "pipeline_root_houseprice")
PIPELINE_ROOT = f"gs://{BUCKET_NAME}/{PIPELINE_ROOT_FOLDER}"


@pipeline(
    name="houseprice_pipeline",
    pipeline_root=PIPELINE_ROOT,
)
def houseprice_pipeline():
    ingestion_task = data_ingestion()
    ingestion_task.set_cpu_limit("1").set_memory_limit("2G")

    preprocessing_task = preprocessing(
        input_dataset=ingestion_task.outputs["dataset"],
    )
    preprocessing_task.set_cpu_limit("1").set_memory_limit("2G")

    training_task = training(
        preprocessed_dataset=preprocessing_task.outputs["preprocessed_dataset"],
        hyperparameters={
            "n_estimators": 100,
            "max_depth": 10,
            "random_state": 42,
        },
    )
    training_task.set_cpu_limit("2").set_memory_limit("4G")

    evaluation_task = evaluation(
        model=training_task.outputs["model"],
        preprocessed_dataset=preprocessing_task.outputs["preprocessed_dataset"],
    )
    evaluation_task.set_cpu_limit("1").set_memory_limit("2G")


if __name__ == "__main__":
    if BUCKET_NAME in {"your-bucket-name", ""}:
        raise ValueError("Set BUCKET_NAME to your GCS bucket name.")

    compiler.Compiler().compile(
        pipeline_func=houseprice_pipeline,
        package_path="houseprice_pipeline.json",
    )

    aiplatform.init(project=PROJECT_ID, location=LOCATION)

    pipeline_job = aiplatform.PipelineJob(
        display_name="houseprice_pipeline_job",
        template_path="houseprice_pipeline.json",
        pipeline_root=PIPELINE_ROOT,
    )
    pipeline_job.run()
