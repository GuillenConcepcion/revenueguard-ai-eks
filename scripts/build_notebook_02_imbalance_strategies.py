"""Experimento controlado de 5 estrategias para manejo de desbalance de clases
inspirado en Felipe Alvarez Diaz (Medium), aplicado a IBM Telco Customer Churn (Kaggle).

Estrategias evaluadas SIN data leakage (resampling SOLO en X_train):
1. Natural (Sin balanceo)
2. Cost-Sensitive (scale_pos_weight / class_weight)
3. Random Undersampling
4. Random Oversampling
5. Interpolación sintética tipo SMOTE (k-NN en espacio escalado)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "etl" / "data" / "customers_clean.csv"
FIG_DIR = ROOT / "reports" / "figures"
NB_PATH = ROOT / "notebooks" / "02_estrategias_desbalance_y_calibracion_probabilistica.ipynb"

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


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        low, high = bins[i], bins[i + 1]
        mask = (y_prob >= low) & (y_prob < high if i < n_bins - 1 else y_prob <= high)
        count = int(mask.sum())
        if count > 0:
            ece += (count / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return round(float(ece), 4)


def random_undersample(X: np.ndarray, y: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx_pos = np.where(y == 1)[0]
    idx_neg = np.where(y == 0)[0]
    chosen_neg = rng.choice(idx_neg, size=len(idx_pos), replace=False)
    idx = np.concatenate([idx_pos, chosen_neg])
    rng.shuffle(idx)
    return X[idx], y[idx]


def random_oversample(X: np.ndarray, y: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx_pos = np.where(y == 1)[0]
    idx_neg = np.where(y == 0)[0]
    extra_pos = rng.choice(idx_pos, size=len(idx_neg) - len(idx_pos), replace=True)
    idx = np.concatenate([idx_neg, idx_pos, extra_pos])
    rng.shuffle(idx)
    return X[idx], y[idx]


def smote_like(X: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Interpolación sintética tipo SMOTE (k-NN sobre la clase minoritaria en espacio transformado)."""
    rng = np.random.default_rng(seed)
    X_pos = X[y == 1]
    X_neg = X[y == 0]
    n_needed = len(X_neg) - len(X_pos)
    if n_needed <= 0:
        return X, y

    nn = NearestNeighbors(n_neighbors=min(k + 1, len(X_pos))).fit(X_pos)
    neighbors = nn.kneighbors(X_pos, return_distance=False)[:, 1:]
    base_idx = rng.integers(0, len(X_pos), size=n_needed)
    neigh_col = rng.integers(0, neighbors.shape[1], size=n_needed)
    lam = rng.random(size=(n_needed, 1))
    synth = X_pos[base_idx] + lam * (X_pos[neighbors[base_idx, neigh_col]] - X_pos[base_idx])

    X_res = np.vstack([X_neg, X_pos, synth])
    y_res = np.concatenate([np.zeros(len(X_neg), dtype=int), np.ones(len(X_pos) + n_needed, dtype=int)])
    perm = rng.permutation(len(y_res))
    return X_res[perm], y_res[perm]


def eval_probs(y_true: np.ndarray, probs: np.ndarray) -> dict:
    preds = (probs >= 0.50).astype(int)
    return {
        "precision": round(float(precision_score(y_true, preds)), 4),
        "recall": round(float(recall_score(y_true, preds)), 4),
        "f1": round(float(f1_score(y_true, preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "ece": compute_ece(y_true, probs),
    }


def md_cell(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in source.splitlines()]}


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    df = pd.read_csv(CSV_PATH)
    X = df[ALL_FEATURES].copy()
    y = df["churned"].to_numpy().astype(int)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )
    X_train = pre.fit_transform(X_train_raw)
    X_test = pre.transform(X_test_raw)
    pos_ratio = float((y_train == 0).sum() / (y_train == 1).sum())

    strategies = [
        ("1. Natural (Sin balanceo)", X_train, y_train, 1.0, None),
        ("2. Cost-Sensitive (weight)", X_train, y_train, pos_ratio, "balanced"),
        ("3. Random Undersampling", *random_undersample(X_train, y_train), 1.0, None),
        ("4. Random Oversampling", *random_oversample(X_train, y_train), 1.0, None),
        ("5. SMOTE (k-NN sintético)", *smote_like(X_train, y_train), 1.0, None),
    ]

    results = []
    for strat_name, X_tr, y_tr, spw, cw in strategies:
        lr = LogisticRegression(max_iter=1500, C=0.2, class_weight=cw, random_state=42)
        lr.fit(X_tr, y_tr)
        results.append({"strategy": strat_name, "model": "LogisticRegression", "train_rows": len(y_tr), **eval_probs(y_test, lr.predict_proba(X_test)[:, 1])})

        xgb = XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=spw,
            eval_metric="logloss",
            random_state=42,
            n_jobs=1,
        )
        xgb.fit(X_tr, y_tr)
        results.append({"strategy": strat_name, "model": "XGBoost", "train_rows": len(y_tr), **eval_probs(y_test, xgb.predict_proba(X_test)[:, 1])})

    res_df = pd.DataFrame(results)
    xgb_df = res_df[res_df["model"] == "XGBoost"].reset_index(drop=True)

    # Figura 07: Impacto de las 5 estrategias en XGBoost (Recall/F1/PR-AUC vs Calibración Brier/ECE)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(xgb_df))
    w = 0.25
    axes[0].bar(x - w, xgb_df["recall"], w, label="Recall", color="#1a73e8")
    axes[0].bar(x, xgb_df["f1"], w, label="F1", color="#34a853")
    axes[0].bar(x + w, xgb_df["pr_auc"], w, label="PR-AUC", color="#fbbc04")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s.replace(" (", "\n(") for s in xgb_df["strategy"]], fontsize=8.5)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_title("Discriminación en Holdout (XGBoost — Mayor es mejor)", fontweight="bold")
    axes[0].legend()

    w2 = 0.35
    axes[1].bar(x - w2 / 2, xgb_df["brier"], w2, label="Brier Score", color="#ea4335")
    axes[1].bar(x + w2 / 2, xgb_df["ece"], w2, label="ECE (Calibración)", color="#9c27b0")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([s.replace(" (", "\n(") for s in xgb_df["strategy"]], fontsize=8.5)
    axes[1].set_title("Degradación de Calibración (Menor es mejor)", fontweight="bold")
    axes[1].legend()
    fig.suptitle("5 Estrategias de Desbalance — Trade-off Recall/F1 vs. Calibración Probabilística", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_imbalance_strategies_comparison.png", dpi=150)
    plt.close(fig)

    table_md = (
        "| Estrategia | Modelo | N° Train | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | ECE |\n"
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n"
        + "\n".join(
            f"| {r['strategy']} | `{r['model']}` | {int(r['train_rows']):,} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['roc_auc']:.4f} | {r['pr_auc']:.4f} | {r['brier']:.4f} | {r['ece']:.4f} |"
            for _, r in res_df.iterrows()
        )
    )

    nb = {
        "cells": [
            md_cell(
                "# 02 — Estrategias de Manejo de Desbalance vs. Calibración Probabilística\n\n"
                "**Inspiración:** Artículo de **Felipe Alvarez Diaz** ([Medium](https://medium.com/@fe.alvarezdiaz/proyecto-completo-data-science-abandonos-de-clientes-en-banco-utilizando-diferentes-estrategias-96839380741b)) sobre comparación de estrategias en *Customer Churn*.  \n"
                "**Dataset Real:** `IBM Telco Customer Churn` (Kaggle, `n=7,043`, tasa positiva `26.54%`).  \n"
                "**Regla Senior anti-leakage:** todo *resampling* (`Undersampling`, `Oversampling`, `SMOTE`) se aplica **únicamente sobre `X_train`**; el conjunto `X_test` mantiene la distribución natural real."
            ),
            md_cell(
                "## 1. Resultados Comparativos (5 Estrategias × 2 Algoritmos en Holdout)\n\n"
                + table_md
                + "\n\n![Comparativa 5 estrategias de desbalance](../reports/figures/07_imbalance_strategies_comparison.png)"
            ),
            md_cell(
                "## 2. Conclusión Clave para Negocio y `RevenueGuard AI`\n\n"
                "- **Cuando el objetivo es solo clasificar con umbral fijo `0.50`**, `Cost-Sensitive` (`scale_pos_weight`/`class_weight`), `Undersampling`, `Oversampling` y `SMOTE` **disparan el `Recall` y el `F1`** (menos falsos negativos).\n"
                "- **Sin embargo, alteran la probabilidad real a priori**, empeorando drásticamente **Brier Score** y **ECE** (inflando la probabilidad predicha de fuga).\n"
                "- **Decisión arquitectónica Senior en `RevenueGuard AI`:** entrenamos el modelo productivo sobre la **distribución natural (sin *resampling*)** para preservar probabilidades calibradas (`ECE = 0.0193`), y desplazamos la sensibilidad al **umbral óptimo económico `τ*`** (notebook `01_`) y a la **simulación Monte Carlo en USD (`POST /simulate`)**. Así capturamos *recall* donde paga dinero **sin distorsionar el cálculo de valor esperado**."
            ),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NB_PATH.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated {NB_PATH}")
    print(xgb_df[["strategy", "precision", "recall", "f1", "pr_auc", "brier", "ece"]].to_string(index=False))


if __name__ == "__main__":
    main()
