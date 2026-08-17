#!/usr/bin/env python3
"""
train_models.py
===============
Online Shopper Purchase-Intent Classification
BITS Pilani WILP | M.Tech (AIML) | Machine Learning - Assignment 2

Trains five supervised classifiers on the UCI "Online Shoppers Purchasing
Intention" dataset, tunes each one with stratified cross-validation, evaluates
them on an untouched hold-out split, and persists everything the Streamlit
front-end needs:

    model/pipeline_<slug>.joblib   fitted preprocessing + estimator pipeline
    model/metrics.json             hold-out metrics + chosen hyper-parameters
    model/feature_schema.json      column contract used to validate uploads
    test_data.csv                  the hold-out split (features + true label)

Run from the repository root:

    python model/train_models.py --csv data/online_shoppers_intention.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# --------------------------------------------------------------------------- #
# Project configuration
# --------------------------------------------------------------------------- #

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / "model"
DEFAULT_CSV = REPO_ROOT / "data" / "online_shoppers_intention.csv"

TARGET_COLUMN = "Revenue"
HOLDOUT_FRACTION = 0.20
SEED = 2025
CV_FOLDS = 5
TUNING_OBJECTIVE = "roc_auc"  # robust choice for an imbalanced binary target

# Session-behaviour measurements -> genuinely continuous, so they get scaled.
CONTINUOUS_COLUMNS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]

# Codes / labels with no meaningful ordering -> one-hot encoded.
DISCRETE_COLUMNS = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]


# --------------------------------------------------------------------------- #
# Data loading and validation
# --------------------------------------------------------------------------- #

def load_shopper_data(csv_path: Path) -> pd.DataFrame:
    """Read the raw dataset and normalise the boolean-ish columns."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}.\n"
            "Download 'online_shoppers_intention.csv' from either\n"
            "  UCI    : https://archive.ics.uci.edu/dataset/468/"
            "online+shoppers+purchasing+intention+dataset\n"
            "  Kaggle : https://www.kaggle.com/datasets/henrysue/online-shoppers-intention\n"
            f"and place it at {csv_path}"
        )

    frame = pd.read_csv(csv_path)
    frame.columns = [c.strip() for c in frame.columns]

    if TARGET_COLUMN not in frame.columns:
        raise KeyError(
            f"Expected a '{TARGET_COLUMN}' column but found: {list(frame.columns)}"
        )

    # 'Revenue' and 'Weekend' arrive as booleans (or the strings TRUE/FALSE).
    for flag in (TARGET_COLUMN, "Weekend"):
        if flag in frame.columns:
            frame[flag] = _coerce_boolean(frame[flag])

    frame = frame.drop_duplicates().reset_index(drop=True)
    return frame


def _coerce_boolean(series: pd.Series) -> pd.Series:
    """Turn True/False/'TRUE'/'yes'/1 into a clean 0/1 integer column."""
    if series.dtype == bool:
        return series.astype(int)
    if pd.api.types.is_numeric_dtype(series):
        return (series != 0).astype(int)
    lookup = {
        "true": 1, "false": 0,
        "yes": 1, "no": 0,
        "1": 1, "0": 0,
        "t": 1, "f": 0,
    }
    return (
        series.astype(str).str.strip().str.lower().map(lookup).fillna(0).astype(int)
    )


def resolve_column_roles(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Match the configured column lists against what the CSV actually holds.

    Falls back to dtype inference for any column the config does not mention,
    so the script still works if the source file gains or renames a field.
    """
    available = [c for c in frame.columns if c != TARGET_COLUMN]

    continuous = [c for c in CONTINUOUS_COLUMNS if c in available]
    discrete = [c for c in DISCRETE_COLUMNS if c in available]

    unaccounted = [c for c in available if c not in continuous + discrete]
    for column in unaccounted:
        if pd.api.types.is_numeric_dtype(frame[column]) and frame[column].nunique() > 12:
            continuous.append(column)
        else:
            discrete.append(column)

    if not continuous and not discrete:
        raise ValueError("No usable feature columns were detected.")

    return continuous, discrete


def assemble_preprocessor(
    continuous: list[str], discrete: list[str]
) -> ColumnTransformer:
    """Scale the continuous block, one-hot the discrete block."""
    continuous_branch = Pipeline(
        steps=[
            ("fill", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    discrete_branch = Pipeline(
        steps=[
            ("fill", SimpleImputer(strategy="most_frequent")),
            ("expand", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("continuous", continuous_branch, continuous),
            ("discrete", discrete_branch, discrete),
        ],
        remainder="drop",
    )


# --------------------------------------------------------------------------- #
# Model zoo
# --------------------------------------------------------------------------- #

def build_model_zoo() -> dict[str, dict]:
    """Estimator + search-grid definition for each of the five required models."""
    return {
        "Logistic Regression": {
            "slug": "logistic_regression",
            "estimator": LogisticRegression(max_iter=3000, random_state=SEED),
            "grid": {
                "learner__C": [0.05, 0.5, 5.0],
                "learner__class_weight": [None, "balanced"],
            },
        },
        "Decision Tree": {
            "slug": "decision_tree",
            "estimator": DecisionTreeClassifier(random_state=SEED),
            "grid": {
                "learner__max_depth": [5, 10, None],
                "learner__min_samples_leaf": [1, 10, 40],
                "learner__class_weight": [None, "balanced"],
            },
        },
        "kNN": {
            "slug": "knn",
            "estimator": KNeighborsClassifier(n_jobs=-1),
            "grid": {
                "learner__n_neighbors": [11, 25, 45],
                "learner__weights": ["uniform", "distance"],
            },
        },
        "Naive Bayes": {
            "slug": "naive_bayes",
            "estimator": GaussianNB(),
            "grid": {
                "learner__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3],
            },
        },
        "Random Forest (Ensemble)": {
            "slug": "random_forest",
            "estimator": RandomForestClassifier(
                n_estimators=400, random_state=SEED, n_jobs=-1
            ),
            "grid": {
                "learner__max_depth": [None, 18],
                "learner__min_samples_leaf": [1, 4],
                "learner__class_weight": [None, "balanced_subsample"],
            },
        },
    }


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #

def score_predictions(
    y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray
) -> dict[str, float]:
    """The six metrics the assignment asks for, in the assignment's order."""
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "AUC": float(roc_auc_score(y_true, y_score)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
    }


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def main() -> int:
    parser = argparse.ArgumentParser(description="Train the shopper-intent model suite.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV,
        help="Path to online_shoppers_intention.csv",
    )
    parser.add_argument(
        "--no-tuning",
        action="store_true",
        help="Skip the grid search and fit each estimator with its defaults.",
    )
    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print("Online Shopper Purchase-Intent | model training")
    print("=" * 74)

    # ---- 1. Load ---------------------------------------------------------- #
    frame = load_shopper_data(args.csv)
    continuous, discrete = resolve_column_roles(frame)
    feature_columns = continuous + discrete

    positives = int(frame[TARGET_COLUMN].sum())
    print(f"\nRows after de-duplication : {len(frame):,}")
    print(f"Feature columns           : {len(feature_columns)} "
          f"({len(continuous)} continuous, {len(discrete)} discrete)")
    print(f"Positive class (purchase) : {positives:,} "
          f"({positives / len(frame):.2%})")

    X = frame[feature_columns]
    y = frame[TARGET_COLUMN].to_numpy()

    # ---- 2. Stratified hold-out ------------------------------------------- #
    X_fit, X_holdout, y_fit, y_holdout = train_test_split(
        X, y, test_size=HOLDOUT_FRACTION, random_state=SEED, stratify=y
    )
    print(f"Training rows             : {len(X_fit):,}")
    print(f"Hold-out rows             : {len(X_holdout):,}")

    # Persist the hold-out split so the Streamlit app can be driven by it.
    holdout_frame = X_holdout.copy()
    holdout_frame[TARGET_COLUMN] = y_holdout
    holdout_path = REPO_ROOT / "test_data.csv"
    holdout_frame.to_csv(holdout_path, index=False)
    print(f"Wrote hold-out split      : {holdout_path.name}")

    # ---- 3. Train every model --------------------------------------------- #
    splitter = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    zoo = build_model_zoo()
    summary: dict[str, dict] = {}

    for label, spec in zoo.items():
        print("\n" + "-" * 74)
        print(f"Fitting: {label}")
        started = time.perf_counter()

        pipeline = Pipeline(
            steps=[
                ("prepare", assemble_preprocessor(continuous, discrete)),
                ("learner", spec["estimator"]),
            ]
        )

        if args.no_tuning:
            fitted = pipeline.fit(X_fit, y_fit)
            chosen_params: dict = {}
            cv_score = float("nan")
        else:
            search = GridSearchCV(
                pipeline,
                param_grid=spec["grid"],
                scoring=TUNING_OBJECTIVE,
                cv=splitter,
                n_jobs=-1,
                refit=True,
            )
            search.fit(X_fit, y_fit)
            fitted = search.best_estimator_
            chosen_params = {
                k.replace("learner__", ""): v for k, v in search.best_params_.items()
            }
            cv_score = float(search.best_score_)
            print(f"  best CV {TUNING_OBJECTIVE}: {cv_score:.4f}")
            print(f"  chosen params  : {chosen_params}")

        # Hold-out evaluation
        y_pred = fitted.predict(X_holdout)
        y_score = fitted.predict_proba(X_holdout)[:, 1]
        metrics = score_predictions(y_holdout, y_pred, y_score)

        elapsed = time.perf_counter() - started
        print(f"  fit time       : {elapsed:.1f}s")
        print("  hold-out       : " + "  ".join(
            f"{k}={v:.4f}" for k, v in metrics.items()
        ))

        # compress=3 keeps the repo (and the Streamlit Cloud cold start) light;
        # the Random Forest drops from ~28 MB to a few MB with no accuracy cost.
        artifact = f"pipeline_{spec['slug']}.joblib"
        joblib.dump(fitted, MODEL_DIR / artifact, compress=3)
        size_mb = (MODEL_DIR / artifact).stat().st_size / 1_048_576
        print(f"  artifact       : {artifact} ({size_mb:.1f} MB)")

        summary[label] = {
            "slug": spec["slug"],
            "artifact": artifact,
            "metrics": metrics,
            "best_params": chosen_params,
            "cv_score": cv_score,
            "fit_seconds": round(elapsed, 2),
        }

    # ---- 4. Persist metadata ---------------------------------------------- #
    ranking = sorted(summary.items(), key=lambda kv: kv[1]["metrics"]["MCC"], reverse=True)
    champion = ranking[0][0]

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "name": "Online Shoppers Purchasing Intention (UCI ID 468)",
            "rows_total": int(len(frame)),
            "rows_train": int(len(X_fit)),
            "rows_holdout": int(len(X_holdout)),
            "n_features": len(feature_columns),
            "target": TARGET_COLUMN,
            "positive_rate": round(positives / len(frame), 6),
        },
        "protocol": {
            "holdout_fraction": HOLDOUT_FRACTION,
            "random_state": SEED,
            "cv_folds": CV_FOLDS,
            "tuning_objective": TUNING_OBJECTIVE,
        },
        "champion": champion,
        "models": summary,
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(payload, indent=2))

    schema = {
        "target": TARGET_COLUMN,
        "continuous": continuous,
        "discrete": discrete,
        "all_features": feature_columns,
    }
    (MODEL_DIR / "feature_schema.json").write_text(json.dumps(schema, indent=2))

    # ---- 5. Console leaderboard ------------------------------------------- #
    print("\n" + "=" * 74)
    print("Hold-out leaderboard (sorted by MCC)")
    print("=" * 74)
    table = pd.DataFrame(
        {name: info["metrics"] for name, info in summary.items()}
    ).T.round(4)
    table = table.loc[[name for name, _ in ranking]]
    print(table.to_string())
    print(f"\nBest overall (by MCC): {champion}")
    print(f"Artifacts written to : {MODEL_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
