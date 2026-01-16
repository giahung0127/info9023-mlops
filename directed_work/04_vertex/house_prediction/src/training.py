import logging
import os

import joblib
import pandas as pd
from kfp.v2.dsl import Dataset, Input, Metrics, Model, Output, component
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

PROJECT_ID = os.environ.get("PROJECT_ID", "ml-pipeline-484413")
REGION = os.environ.get("REGION", "us-central1")
REPOSITORY = os.environ.get("REPOSITORY", "vertex-ai-pipeline-example")
IMAGE_NAME = os.environ.get("IMAGE_NAME", "training")
IMAGE_TAG = os.environ.get("IMAGE_TAG", "latest")
BASE_IMAGE = f"{REGION}-docker.pkg.dev/{PROJECT_ID}/{REPOSITORY}/{IMAGE_NAME}:{IMAGE_TAG}"

TARGET_COLUMN = "price"


@component(
    base_image=BASE_IMAGE,
    output_component_file="training.yaml",
)
def training(
    preprocessed_dataset: Input[Dataset],
    model: Output[Model],
    metrics: Output[Metrics],
    hyperparameters: dict,
):
    """
    Trains the model on the preprocessed dataset.

    Args:
        preprocessed_dataset: Input preprocessed dataset.
        model: Output artifact for the trained model.
        metrics: Output artifact for training metrics.
        hyperparameters: Dictionary of hyperparameters.
    """
    df = pd.read_csv(preprocessed_dataset.path)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset.")

    # Split features and target.
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    hyperparameters = hyperparameters or {}
    random_state = int(hyperparameters.get("random_state", 42))

    # Split into train and validation sets.
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
    )

    # Initialize and train the model.
    rf_model = RandomForestRegressor(
        n_estimators=int(hyperparameters.get("n_estimators", 100)),
        max_depth=hyperparameters.get("max_depth", None),
        random_state=random_state,
    )
    rf_model.fit(X_train, y_train)

    # Make predictions and calculate metrics.
    preds = rf_model.predict(X_val)
    mse = mean_squared_error(y_val, preds)
    r2 = r2_score(y_val, preds)

    metrics.log_metric("mse", float(mse))
    metrics.log_metric("r2", float(r2))

    # Save the model.
    joblib.dump(rf_model, model.path)
    logging.info("Model saved to: %s", model.path)
    logging.info("Validation MSE: %.2f", mse)
    logging.info("Validation R2: %.2f", r2)
