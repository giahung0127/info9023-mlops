import logging
import os

import pandas as pd
from kfp.v2.dsl import Dataset, Output, component

PROJECT_ID = os.environ.get("PROJECT_ID", "ml-pipeline-484413")
REGION = os.environ.get("REGION", "us-central1")
REPOSITORY = os.environ.get("REPOSITORY", "vertex-ai-pipeline-example")
IMAGE_NAME = os.environ.get("IMAGE_NAME", "training")
IMAGE_TAG = os.environ.get("IMAGE_TAG", "latest")
BASE_IMAGE = f"{REGION}-docker.pkg.dev/{PROJECT_ID}/{REPOSITORY}/{IMAGE_NAME}:{IMAGE_TAG}"

BUCKET_NAME = os.environ.get("BUCKET_NAME", "housingdevops-us")
DATASET_GCS_URI = f"gs://{BUCKET_NAME}/data/Housing.csv"


@component(
    base_image=BASE_IMAGE,
    output_component_file="data_ingestion.yaml",
)
def data_ingestion(
    dataset: Output[Dataset],
):
    """
    Loads and prepares the house price dataset.

    Args:
        dataset: Output artifact to store the prepared dataset.
    """
    if BUCKET_NAME in {"your-bucket-name", ""}:
        raise ValueError("Set BUCKET_NAME to your GCS bucket name.")

    # Load the dataset from the GCS bucket.
    logging.info("Starting data ingestion...")
    logging.info("Reading dataset from %s", DATASET_GCS_URI)
    df = pd.read_csv(DATASET_GCS_URI)

    # Save the dataset to the output artifact.
    logging.info("Saving dataset to %s...", dataset.path)
    df.to_csv(dataset.path, index=False)
