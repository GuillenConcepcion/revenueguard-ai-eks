"""Entrenamiento Staff-level sobre IBM Telco Customer Churn (Kaggle).

Incluye:
- StratifiedKFold (5-fold CV) con media ± std
- Hyperparameter tuning (Grid/RandomizedSearchCV) optimizando PR-AUC
- Calibración formal: Brier Score + ECE (Expected Calibration Error) + reliability curve
- Explicabilidad global y background para SHAP local en FastAPI
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import create_engine
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "churn_model.joblib"
BACKGROUND_PATH = ARTIFACTS_DIR / "shap_background.joblib"
METRICS_PATH = ARTIFACTS_DIR / "model_metrics.json"
CSV_PATH = Path(os.getenv("CLEAN_DATA_PATH", ROOT_DIR / "etl" / "data" / "customers_clean.csv"))

NUMERIC_FEATURES = [
    "senior_citizen",
    "partner",
    "dependents",
    "tenure_months",
    "online_security",
    "tech_support",
    "paperless_billing",
    "autopay_enabled",
    "services_count",
    "monthly_charges",
    "total_charges",
]
CATEGORICAL_FEATURES = ["contract_type", "internet_service", "payment_method"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "churned"


def load_training_data() -> pd.DataFrame:
    database_url = os.getenv("DATABASE_URL")
    if database_url:
        try:
            if database_url.startswith("postgresql://"):
                database_url = database_url.replace("postgresql://", "postgresql+psycopg2://", 1)
            engine = create_engine(database_url, pool_pre_ping=True)
            df = pd.read_sql("SELECT * FROM customer_rfm_features", con=engine)
            if len(df) >= 500:
                print(f"Loaded {len(df)} rows from PostgreSQL view customer_rfm_features.")
                return df
        except Exception as exc:
            print(f"PostgreSQL unavailable ({exc}); falling back to CSV.")

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Cleaned Telco CSV not found at {CSV_PATH}. Run etl/etl_pipeline.py first.")
    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} real IBM Telco rows from {CSV_PATH}.")
    return df


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    curve: list[dict] = []
    n = len(y_true)
    for i in range(n_bins):
        low, high = bins[i], bins[i + 1]
        mask = (y_prob >= low) & (y_prob < high if i < n_bins - 1 else y_prob <= high)
        count = int(mask.sum())
        if count == 0:
            continue
        conf = float(y_prob[mask].mean())
        acc = float(y_true[mask].mean())
        ece += (count / n) * abs(acc - conf)
        curve.append(
            {
                "bin_center": round((low + high) / 2.0, 2),
                "mean_predicted_prob": round(conf, 4),
                "observed_churn_rate": round(acc, 4),
                "count": count,
            }
        )
    return round(float(ece), 4), curve


def evaluate_holdout(pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    probs = pipe.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    ece, rel_curve = compute_ece(y_test.to_numpy(), probs, n_bins=10)
    return {
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
        "f1": round(float(f1_score(y_test, preds)), 4),
        "brier_score": round(float(brier_score_loss(y_test, probs)), 4),
        "ece": ece,
        "reliability_curve": rel_curve,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def compute_shap_global(pipe: Pipeline, X_train: pd.DataFrame, X_test: pd.DataFrame) -> tuple[list[dict], np.ndarray]:
    pre = pipe.named_steps["preprocessor"]
    model = pipe.named_steps["model"]
    feature_names = list(pre.get_feature_names_out())

    X_train_t = pre.transform(X_train)
    X_test_t = pre.transform(X_test)
    # Background compacto para SHAP local rápido en FastAPI
    rng = np.random.default_rng(42)
    bg_idx = rng.choice(len(X_train_t), size=min(150, len(X_train_t)), replace=False)
    bg_sample = X_train_t[bg_idx]

    if isinstance(model, LogisticRegression):
        explainer = shap.LinearExplainer(model, bg_sample)
        shap_vals = explainer.shap_values(X_test_t)
    else:
        explainer = shap.TreeExplainer(model)
        raw_vals = explainer.shap_values(X_test_t)
        if isinstance(raw_vals, list):
            shap_vals = raw_vals[1]
        elif raw_vals.ndim == 3:
            shap_vals = raw_vals[:, :, 1]
        else:
            shap_vals = raw_vals

    mean_abs = np.abs(shap_vals).mean(axis=0)
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in feature_names]
    global_imp = sorted(
        [{"feature": name, "importance": round(float(val), 4)} for name, val in zip(clean_names, mean_abs)],
        key=lambda x: x["importance"],
        reverse=True,
    )
    return global_imp[:15], bg_sample


def main() -> None:
    df = load_training_data()
    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    searches = {
        "LogisticRegression (Baseline)": GridSearchCV(
            Pipeline([("preprocessor", build_preprocessor()), ("model", LogisticRegression(max_iter=1500, random_state=42))]),
            param_grid={"model__C": [0.05, 0.2, 1.0, 3.0], "model__class_weight": [None, "balanced"]},
            scoring="average_precision",
            cv=cv,
            n_jobs=-1,
        ),
        "RandomForest (Tuned)": RandomizedSearchCV(
            Pipeline([("preprocessor", build_preprocessor()), ("model", RandomForestClassifier(random_state=42, n_jobs=-1))]),
            param_distributions={
                "model__n_estimators": [200, 350],
                "model__max_depth": [6, 8, 12, None],
                "model__min_samples_leaf": [3, 6, 12],
            },
            n_iter=8,
            scoring="average_precision",
            cv=cv,
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost (Tuned)": RandomizedSearchCV(
            Pipeline(
                [
                    ("preprocessor", build_preprocessor()),
                    ("model", XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=1)),
                ]
            ),
            param_distributions={
                "model__n_estimators": [120, 200, 300],
                "model__max_depth": [3, 4, 5],
                "model__learning_rate": [0.03, 0.05, 0.08],
                "model__subsample": [0.8, 0.9, 1.0],
                "model__colsample_bytree": [0.7, 0.85, 1.0],
            },
            n_iter=10,
            scoring="average_precision",
            cv=cv,
            random_state=42,
            n_jobs=-1,
        ),
    }

    comparison: list[dict] = []
    fitted: dict[str, Pipeline] = {}

    for name, search in searches.items():
        search.fit(X_train, y_train)
        best_pipe = search.best_estimator_
        cv_scores = cross_validate(
            best_pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision", "brier": "neg_brier_score"},
            n_jobs=-1,
        )
        holdout = evaluate_holdout(best_pipe, X_test, y_test)
        entry = {
            "model": name,
            "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
            "cv_roc_auc_mean": round(float(cv_scores["test_roc_auc"].mean()), 4),
            "cv_roc_auc_std": round(float(cv_scores["test_roc_auc"].std()), 4),
            "cv_pr_auc_mean": round(float(cv_scores["test_pr_auc"].mean()), 4),
            "cv_pr_auc_std": round(float(cv_scores["test_pr_auc"].std()), 4),
            "cv_brier_mean": round(float(-cv_scores["test_brier"].mean()), 4),
            **holdout,
        }
        comparison.append(entry)
        fitted[name] = best_pipe
        print(
            f"[{name}] CV PR-AUC={entry['cv_pr_auc_mean']}±{entry['cv_pr_auc_std']} | "
            f"Holdout ROC-AUC={entry['roc_auc']} | PR-AUC={entry['pr_auc']} | "
            f"Brier={entry['brier_score']} | ECE={entry['ece']}"
        )

    # Selección objetiva por mejor PR-AUC en CV (más estable que single split), desempate por menor Brier
    best_entry = sorted(comparison, key=lambda r: (-r["cv_pr_auc_mean"], r["brier_score"]))[0]
    best_name = best_entry["model"]
    best_pipe = fitted[best_name]

    shap_global, bg_sample = compute_shap_global(best_pipe, X_train, X_test)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, MODEL_PATH)
    joblib.dump(bg_sample, BACKGROUND_PATH)

    payload = {
        "dataset": "IBM Telco Customer Churn (Kaggle)",
        "selected_model": best_name,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "cv_strategy": "StratifiedKFold(n_splits=5)",
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "churn_rate": round(float(y.mean()), 4),
        "metrics": best_entry,
        "model_comparison": comparison,
        "feature_importance": shap_global,
        "features": ALL_FEATURES,
    }
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nPromoted model: {best_name} -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
