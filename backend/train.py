"""Entrenamiento reproducible con selección Baseline -> RandomForest -> XGBoost (cero leakage)."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import create_engine
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "churn_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "model_metrics.json"
CSV_PATH = ROOT_DIR / "etl" / "data" / "customers_clean.csv"

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "discount_pct",
    "support_tickets_90d",
    "recency_days",
    "frequency_orders_12m",
    "autopay_enabled",
]
CATEGORICAL_FEATURES = ["contract_type", "internet_service"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "churned"


def load_training_data() -> pd.DataFrame:
    database_url = os.getenv("DATABASE_URL")
    if database_url:
        try:
            engine = create_engine(database_url, pool_pre_ping=True)
            df = pd.read_sql("SELECT * FROM customer_rfm_features", con=engine)
            if len(df) >= 100:
                print(f"Loaded {len(df)} rows from PostgreSQL view customer_rfm_features.")
                return df
        except Exception as exc:
            print(f"PostgreSQL unavailable ({exc}); falling back to CSV.")

    if CSV_PATH.exists():
        df = pd.read_csv(CSV_PATH)
        print(f"Loaded {len(df)} rows from {CSV_PATH}.")
        return df

    sys.path.insert(0, str(ROOT_DIR))
    from etl.etl_pipeline import generate_customer_dataset, save_clean_csv

    df = generate_customer_dataset()
    save_clean_csv(df, CSV_PATH)
    return df


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def build_candidates() -> dict[str, Pipeline]:
    return {
        "LogisticRegression (Baseline)": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
            ]
        ),
        "RandomForest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1)),
            ]
        ),
        "XGBoost": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=180,
                        max_depth=4,
                        learning_rate=0.06,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        eval_metric="logloss",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def evaluate_model(pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    probs = pipe.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
        "f1": round(float(f1_score(y_test, preds)), 4),
        "brier_score": round(float(brier_score_loss(y_test, probs)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main() -> None:
    df = load_training_data()
    df["autopay_enabled"] = df["autopay_enabled"].astype(int)

    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    candidates = build_candidates()
    comparison: list[dict] = []
    fitted: dict[str, Pipeline] = {}

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        metrics = evaluate_model(pipe, X_test, y_test)
        comparison.append({"model": name, **metrics})
        fitted[name] = pipe
        print(
            f"[{name}] ROC-AUC={metrics['roc_auc']} | PR-AUC={metrics['pr_auc']} | "
            f"F1={metrics['f1']} | Brier={metrics['brier_score']}"
        )

    # Selección objetiva: mejor PR-AUC con desempate por menor Brier score (calibración)
    best_entry = sorted(comparison, key=lambda r: (-r["pr_auc"], r["brier_score"]))[0]
    best_name = best_entry["model"]
    best_pipe = fitted[best_name]

    perm = permutation_importance(
        best_pipe, X_test, y_test, n_repeats=8, random_state=42, scoring="average_precision"
    )
    importances = sorted(
        [
            {"feature": col, "importance": round(float(max(val, 0.0)), 4)}
            for col, val in zip(ALL_FEATURES, perm.importances_mean)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, MODEL_PATH)

    payload = {
        "selected_model": best_name,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "churn_rate": round(float(y.mean()), 4),
        "metrics": best_entry,
        "model_comparison": comparison,
        "feature_importance": importances,
        "features": ALL_FEATURES,
    }
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nPromoted model: {best_name} -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
