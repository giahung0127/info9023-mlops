import logging
import os

import pandas as pd
from kfp.v2.dsl import Dataset, Input, Output, component
from sklearn.preprocessing import StandardScaler

PROJECT_ID = os.environ.get("PROJECT_ID", "ml-pipeline-484413")
REGION = os.environ.get("REGION", "us-central1")
REPOSITORY = os.environ.get("REPOSITORY", "vertex-ai-pipeline-example")
IMAGE_NAME = os.environ.get("IMAGE_NAME", "training")
IMAGE_TAG = os.environ.get("IMAGE_TAG", "latest")
BASE_IMAGE = f"{REGION}-docker.pkg.dev/{PROJECT_ID}/{REPOSITORY}/{IMAGE_NAME}:{IMAGE_TAG}"

TARGET_COLUMN = "price"


@component(
    base_image=BASE_IMAGE,
    output_component_file="preprocessing.yaml",
)
def preprocessing(
    input_dataset: Input[Dataset],
    preprocessed_dataset: Output[Dataset],
):
    """
    Preprocesses the dataset for training.

    Args:
        input_dataset: Input dataset from the data ingestion step.
        preprocessed_dataset: Output artifact for the preprocessed dataset.
    """

    df = pd.read_csv(input_dataset.path)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset.")

    y = df[TARGET_COLUMN].reset_index(drop=True)
    X = df.drop(columns=[TARGET_COLUMN])

    # Scale numerical features.
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [col for col in X.columns if col not in numeric_cols]

    if numeric_cols:
        scaler = StandardScaler()
        X_num = pd.DataFrame(
            scaler.fit_transform(X[numeric_cols]),
            columns=numeric_cols,
        )
    else:
        X_num = pd.DataFrame()

    # Encode categorical features.
    if categorical_cols:
        X_cat = pd.get_dummies(X[categorical_cols], drop_first=True)
    else:
        X_cat = pd.DataFrame()

    # Save the preprocessed dataset to the output artifact.
    df_processed = pd.concat([X_num, X_cat, y], axis=1)
    df_processed.to_csv(preprocessed_dataset.path, index=False)
    logging.info("Preprocessed dataset saved to: %s", preprocessed_dataset.path)
