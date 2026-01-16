import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path("data") / "Housing.csv"
OUTPUT_DIR = Path("local_outputs")
TARGET_CANDIDATES = ("price", "Price")


def resolve_target_column(columns):
    for name in TARGET_CANDIDATES:
        if name in columns:
            return name
    raise ValueError(
        f"Target column not found. Expected one of {TARGET_CANDIDATES}. "
        f"Columns: {list(columns)[:10]}..."
    )


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing dataset at {DATA_PATH}. Put Housing.csv in the data/ folder."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    target_column = resolve_target_column(df.columns)

    y = df[target_column].reset_index(drop=True)
    X = df.drop(columns=[target_column])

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

    if categorical_cols:
        X_cat = pd.get_dummies(X[categorical_cols], drop_first=True)
    else:
        X_cat = pd.DataFrame()

    df_processed = pd.concat([X_num, X_cat, y], axis=1)
    preprocessed_path = OUTPUT_DIR / "preprocessed.csv"
    df_processed.to_csv(preprocessed_path, index=False)

    X_processed = df_processed.drop(columns=[target_column])
    y_processed = df_processed[target_column]

    X_train, X_val, y_train, y_val = train_test_split(
        X_processed,
        y_processed,
        test_size=0.2,
        random_state=42,
    )

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_val)
    mse = mean_squared_error(y_val, preds)
    r2 = r2_score(y_val, preds)

    model_path = OUTPUT_DIR / "model.joblib"
    joblib.dump(model, model_path)

    metrics = {"mse": float(mse), "r2": float(r2)}
    metrics_path = OUTPUT_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    report_path = OUTPUT_DIR / "report.txt"
    report_path.write_text(
        f"MSE: {mse:.4f}\nR2: {r2:.4f}\n",
        encoding="utf-8",
    )

    print(f"Saved preprocessed data: {preprocessed_path}")
    print(f"Saved model: {model_path}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
