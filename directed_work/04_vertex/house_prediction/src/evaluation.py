import base64
import io
import logging
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from kfp.v2.dsl import Dataset, HTML, Input, Metrics, Model, Output, component
from sklearn.metrics import mean_squared_error, r2_score

PROJECT_ID = os.environ.get("PROJECT_ID", "ml-pipeline-484413")
REGION = os.environ.get("REGION", "us-central1")
REPOSITORY = os.environ.get("REPOSITORY", "vertex-ai-pipeline-example")
IMAGE_NAME = os.environ.get("IMAGE_NAME", "training")
IMAGE_TAG = os.environ.get("IMAGE_TAG", "latest")
BASE_IMAGE = f"{REGION}-docker.pkg.dev/{PROJECT_ID}/{REPOSITORY}/{IMAGE_NAME}:{IMAGE_TAG}"

TARGET_COLUMN = "price"


@component(
    base_image=BASE_IMAGE,
    output_component_file="evaluation.yaml",
)
def evaluation(
    model: Input[Model],
    preprocessed_dataset: Input[Dataset],
    metrics: Output[Metrics],
    html: Output[HTML],
):
    """
    Evaluates the model's performance and generates visualizations.

    Args:
        model: Input trained model.
        preprocessed_dataset: Input preprocessed dataset.
        metrics: Output artifact for evaluation metrics.
        html: Output artifact for visualization HTML.
    """
    # Load the model and dataset.
    df = pd.read_csv(preprocessed_dataset.path)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset.")

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # Make predictions.
    rf_model = joblib.load(model.path)
    preds = rf_model.predict(X)

    # Calculate metrics.
    mse = mean_squared_error(y, preds)
    r2 = r2_score(y, preds)

    # Save the metrics.
    metrics.log_metric("mse", float(mse))
    metrics.log_metric("r2", float(r2))

    # Create visualizations.
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y, preds, alpha=0.6)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title("Actual vs Predicted")
    ax.grid(True, linestyle="--", alpha=0.4)

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    encoded = base64.b64encode(buffer.read()).decode("utf-8")

    # Save the HTML report.
    html_content = f"""<html>
<head><title>Evaluation Report</title></head>
<body>
  <h2>Evaluation Metrics</h2>
  <ul>
    <li>MSE: {mse:.4f}</li>
    <li>R2: {r2:.4f}</li>
  </ul>
  <h2>Actual vs Predicted</h2>
  <img src="data:image/png;base64,{encoded}" alt="Actual vs Predicted"/>
</body>
</html>
"""

    with open(html.path, "w", encoding="utf-8") as f:
        f.write(html_content)

    logging.info("Evaluation report saved to: %s", html.path)
