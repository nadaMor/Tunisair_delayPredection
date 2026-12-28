import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.preprocessing import StandardScaler


def parse_datetime(series: pd.Series, dot_format: str | None = None) -> pd.Series:
    if dot_format:
        return pd.to_datetime(series, format=dot_format, errors="coerce")
    return pd.to_datetime(series, errors="coerce")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["DATOP"] = parse_datetime(result["DATOP"])
    result["STD"] = parse_datetime(result["STD"])
    result["STA"] = parse_datetime(result["STA"], "%Y-%m-%d %H.%M.%S")

    result["departure_hour"] = result["STD"].dt.hour
    result["departure_month"] = result["STD"].dt.month
    result["departure_dayofweek"] = result["STD"].dt.day_of_week
    result["operation_month"] = result["DATOP"].dt.month

    scheduled_duration = (result["STA"] - result["STD"]).dt.total_seconds() / 60
    # Negative and multi-month durations in the source are anomalous.
    result["scheduled_duration"] = scheduled_duration.clip(lower=0, upper=24 * 60)
    return result


def get_features() -> list[str]:
    return [
        "departure_hour",
        "departure_month",
        "departure_dayofweek",
        "operation_month",
        "scheduled_duration",
        "DEPSTN",
        "ARRSTN",
        "FLTID",
        "AC",
    ]


def make_linear_model(numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numeric, numeric_features),
        ("categorical", categorical, categorical_features),
    ])
    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", Ridge(alpha=10.0)),
    ])


def make_histogram_model(numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
    preprocessing = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric_features),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "ordinal",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                        encoded_missing_value=-1,
                    ),
                ),
            ]),
            categorical_features,
        ),
    ])
    return Pipeline([
        ("preprocessing", preprocessing),
        (
            "model",
            HistGradientBoostingRegressor(
                learning_rate=0.08,
                max_iter=250,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                random_state=42,
            ),
        ),
    ])


def chronological_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = df.sort_values("STD")
    split_index = int(len(ordered) * 0.8)
    return ordered.iloc[:split_index].copy(), ordered.iloc[split_index:].copy()


def evaluate(model: Pipeline, x_test: pd.DataFrame, y_test: np.ndarray) -> dict[str, float]:
    predictions = np.clip(model.predict(x_test), 0, None)
    return {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Tunisair flight delay models.")
    parser.add_argument("--train", default="data/Train.csv")
    parser.add_argument("--test", default="data/Test.csv")
    parser.add_argument("--output", default="submission.csv")
    args = parser.parse_args()

    workspace = Path(__file__).resolve().parent
    train_path = workspace / args.train
    test_path = workspace / args.test
    output_path = workspace / args.output

    train = add_features(pd.read_csv(train_path))
    test = add_features(pd.read_csv(test_path))
    train = train.dropna(subset=["STD", "target"])
    features = get_features()

    numeric_features = [
        "departure_hour",
        "departure_month",
        "departure_dayofweek",
        "operation_month",
        "scheduled_duration",
    ]
    categorical_features = ["DEPSTN", "ARRSTN", "FLTID", "AC"]

    train_split, validation_split = chronological_split(train)
    x_train = train_split[features]
    y_train = train_split["target"].to_numpy()
    x_validation = validation_split[features]
    y_validation = validation_split["target"].to_numpy()

    candidates = {
        "ridge": make_linear_model(numeric_features, categorical_features),
        "histogram": make_histogram_model(numeric_features, categorical_features),
    }
    results: dict[str, dict[str, float]] = {}
    for name, candidate in candidates.items():
        print(f"Training {name}...")
        candidate.fit(x_train, y_train)
        results[name] = evaluate(candidate, x_validation, y_validation)
        print(f"{name}: {results[name]}")

    best_name = min(results, key=lambda name: results[name]["rmse"])
    best_model = candidates[best_name]
    best_model.fit(train[features], train["target"].to_numpy())

    test_predictions = np.clip(best_model.predict(test[features]), 0, None)
    submission = pd.DataFrame({"ID": test["ID"], "target": test_predictions})
    submission.to_csv(output_path, index=False)

    model_path = workspace / "flight_delay_model.joblib"
    joblib.dump(best_model, model_path)
    metrics_path = workspace / "model_metrics.json"
    metrics_path.write_text(
        json.dumps({"validation": results, "best_model": best_name}, indent=2),
        encoding="utf-8",
    )

    print(f"Best model: {best_name}")
    print(f"Submission: {output_path}")
    print(f"Model: {model_path}")


if __name__ == "__main__":
    main()
