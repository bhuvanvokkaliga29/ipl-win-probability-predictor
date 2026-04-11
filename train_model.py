from __future__ import annotations

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ipl_predictor import FEATURE_COLUMNS, build_training_frame, compute_summary_lists

try:
    from sklearn.base import clone
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
except Exception as exc:
    raise SystemExit(
        "Could not import scikit-learn with the current environment. "
        "Install the project dependencies in a fresh virtual environment with "
        "`pip install -r requirements.txt` and then rerun `python train_model.py`."
    ) from exc


ARTIFACTS_DIR = Path("artifacts")
BUNDLE_PATH = ARTIFACTS_DIR / "model_bundle.pkl"
METRICS_PATH = ARTIFACTS_DIR / "model_metrics.json"
LEGACY_PIPE_PATH = Path("pipe.pkl")

CATEGORICAL_FEATURES = ["batting_team", "bowling_team", "city"]
NUMERIC_FEATURES = [column for column in FEATURE_COLUMNS if column not in CATEGORICAL_FEATURES]


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
            (
                "num",
                Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))]),
                NUMERIC_FEATURES,
            ),
        ]
    )


def build_models() -> dict[str, object]:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1200,
            solver="liblinear",
            class_weight="balanced",
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=160,
            min_samples_leaf=2,
            max_depth=18,
            random_state=42,
            n_jobs=1,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=160,
            min_samples_leaf=2,
            max_depth=18,
            random_state=42,
            n_jobs=1,
        ),
    }


def fit_model(model_name: str, estimator: object, x_train, y_train, x_test, y_test) -> tuple[Pipeline, dict[str, float], np.ndarray]:
    pipeline = Pipeline(
        steps=[
            ("prep", build_preprocessor()),
            ("model", clone(estimator)),
        ]
    )
    pipeline.fit(x_train, y_train)
    probabilities = pipeline.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "log_loss": float(log_loss(y_test, probabilities)),
    }
    print(
        f"{model_name}: "
        f"accuracy={metrics['accuracy']:.4f}, "
        f"roc_auc={metrics['roc_auc']:.4f}, "
        f"log_loss={metrics['log_loss']:.4f}"
    )
    return pipeline, metrics, probabilities


def main() -> None:
    print("Preparing training data...")
    training_frame = build_training_frame()
    teams, cities = compute_summary_lists(training_frame)

    x = training_frame.drop(columns=["result"])
    y = training_frame["result"]
    groups = training_frame["match_id"]

    splitter = GroupShuffleSplit(test_size=0.2, n_splits=1, random_state=42)
    train_idx, test_idx = next(splitter.split(x, y, groups))

    x_train = x.iloc[train_idx].drop(columns=["match_id"])
    x_test = x.iloc[test_idx].drop(columns=["match_id"])
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    trained_models: dict[str, Pipeline] = {}
    model_metrics: dict[str, dict[str, float]] = {}
    probability_matrix: dict[str, np.ndarray] = {}

    print("Training models...")
    for model_name, estimator in build_models().items():
        pipeline, metrics, probabilities = fit_model(model_name, estimator, x_train, y_train, x_test, y_test)
        trained_models[model_name] = pipeline
        model_metrics[model_name] = metrics
        probability_matrix[model_name] = probabilities

    ensemble_probabilities = np.mean(np.column_stack(list(probability_matrix.values())), axis=1)
    ensemble_predictions = (ensemble_probabilities >= 0.5).astype(int)
    model_metrics["ensemble_average"] = {
        "accuracy": float(accuracy_score(y_test, ensemble_predictions)),
        "roc_auc": float(roc_auc_score(y_test, ensemble_probabilities)),
        "log_loss": float(log_loss(y_test, ensemble_probabilities)),
    }
    print(
        "ensemble_average: "
        f"accuracy={model_metrics['ensemble_average']['accuracy']:.4f}, "
        f"roc_auc={model_metrics['ensemble_average']['roc_auc']:.4f}, "
        f"log_loss={model_metrics['ensemble_average']['log_loss']:.4f}"
    )

    best_model_name = max(model_metrics, key=lambda name: model_metrics[name]["roc_auc"] if name != "ensemble_average" else -1)

    ARTIFACTS_DIR.mkdir(exist_ok=True)

    bundle = {
        "bundle_version": 2,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_columns": FEATURE_COLUMNS,
        "teams": teams,
        "cities": cities,
        "models": trained_models,
        "model_metrics": model_metrics,
        "best_model_name": best_model_name,
        "training_rows": int(len(training_frame)),
        "match_count": int(training_frame["match_id"].nunique()),
    }

    with BUNDLE_PATH.open("wb") as bundle_file:
        pickle.dump(bundle, bundle_file)
    with LEGACY_PIPE_PATH.open("wb") as legacy_file:
        pickle.dump(trained_models[best_model_name], legacy_file)
    with METRICS_PATH.open("w", encoding="utf-8") as metrics_file:
        json.dump(bundle["model_metrics"], metrics_file, indent=2)

    print(f"Saved model bundle to {BUNDLE_PATH}")
    print(f"Saved compatibility pipeline to {LEGACY_PIPE_PATH}")
    print(f"Saved model metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
