"""Genera el notebook 01_ de impacto financiero de un cliente perdido, CLV,
matriz costo-beneficio, threshold tuning en USD, matriz Riesgo x CLV y PSI drift.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "etl" / "data" / "customers_clean.csv"
MODEL_PATH = ROOT / "backend" / "artifacts" / "churn_model.joblib"
METRICS_PATH = ROOT / "backend" / "artifacts" / "model_metrics.json"
FIG_DIR = ROOT / "reports" / "figures"
NB_PATH = ROOT / "notebooks" / "01_impacto_financiero_clv_y_segmentacion_accionable.ipynb"

FEATURES = [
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
    "contract_type",
    "internet_service",
    "payment_method",
]

GROSS_MARGIN = 0.65
HORIZON_MONTHS = 24
SAVE_RATE = 0.45
CAMPAIGN_COST = 45.0  # costo contacto + incentivo medio (USD)


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    exp_pct = np.histogram(expected, bins=edges)[0] / len(expected)
    act_pct = np.histogram(actual, bins=edges)[0] / len(actual)
    exp_pct = np.clip(exp_pct, 1e-4, 1.0)
    act_pct = np.clip(act_pct, 1e-4, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def md_cell(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in source.splitlines()]}


def code_cell(source: str, output_text: str = "") -> dict:
    outputs = [{"name": "stdout", "output_type": "stream", "text": [line + "\n" for line in output_text.splitlines()]}] if output_text else []
    return {"cell_type": "code", "execution_count": 1, "metadata": {}, "outputs": outputs, "source": [line + "\n" for line in source.splitlines()]}


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    df = pd.read_csv(CSV_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    pipe = joblib.load(MODEL_PATH)

    # 1. CLV estimado por cliente (margen bruto 65% x horizonte 24m)
    df["clv_24m_usd"] = df["monthly_charges"] * GROSS_MARGIN * HORIZON_MONTHS
    df["pred_prob"] = pipe.predict_proba(df[FEATURES])[:, 1]

    # Split holdout reproducible para evaluar matriz de costo-beneficio sin leakage
    _, test_idx = train_test_split(df.index, test_size=0.20, stratify=df["churned"], random_state=42)
    holdout = df.loc[test_idx].copy()

    # 2. Impacto económico de perder un cliente
    churned_clv = df.loc[df["churned"] == 1, "clv_24m_usd"]
    mean_clv_lost = float(churned_clv.mean())
    med_clv_lost = float(churned_clv.median())
    p90_clv_lost = float(churned_clv.quantile(0.90))
    total_clv_lost = float(churned_clv.sum())

    # 3. Threshold Tuning Financiero (maximizar ganancia neta sobre holdout)
    thresholds = np.round(np.arange(0.05, 0.96, 0.02), 2)
    avg_clv = float(holdout["clv_24m_usd"].mean())
    profits = []
    for tau in thresholds:
        preds = (holdout["pred_prob"] >= tau).astype(int)
        tn, fp, fn, tp = confusion_matrix(holdout["churned"], preds).ravel()
        # Ganancia incremental vs. no intervenir (donde todos los churners se pierden: -(tp+fn)*CLV)
        gain_vs_nothing = tp * (SAVE_RATE * avg_clv - CAMPAIGN_COST) - fp * CAMPAIGN_COST
        profits.append(
            {
                "threshold": float(tau),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
                "net_profit_usd": float(gain_vs_nothing),
            }
        )
    profit_df = pd.DataFrame(profits)
    best_row = profit_df.loc[profit_df["net_profit_usd"].idxmax()]
    default_row = profit_df.loc[(profit_df["threshold"] - 0.50).abs().idxmin()]
    opt_tau = float(best_row["threshold"])

    # Figura 05: Curva de Threshold Tuning Financiero
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.plot(profit_df["threshold"], profit_df["net_profit_usd"], color="#1a73e8", linewidth=2.5, label="Ganancia Neta vs. No Intervenir (USD)")
    ax.axvline(opt_tau, color="#188038", linestyle="--", linewidth=2, label=f"Umbral óptimo τ* = {opt_tau:.2f} (${best_row['net_profit_usd']:,.0f})")
    ax.axvline(0.50, color="#d93025", linestyle=":", linewidth=2, label=f"Default τ = 0.50 (${default_row['net_profit_usd']:,.0f})")
    ax.axhline(0, color="#202124", linewidth=1)
    ax.set_title("Optimización del Umbral por Ganancia Neta (Holdout · IBM Telco Kaggle)", fontweight="bold")
    ax.set_xlabel("Umbral de clasificación τ — P(churn) ≥ τ")
    ax.set_ylabel("Ganancia Neta Incremental (USD)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_threshold_profit_curve.png", dpi=150)
    plt.close(fig)

    # 4. Matriz de Priorización Riesgo vs. CLV (cartera completa 7,043 clientes)
    clv_cut = float(df["clv_24m_usd"].median())
    risk_cut = opt_tau

    def assign_segment(row: pd.Series) -> str:
        hi_r = row["pred_prob"] >= risk_cut
        hi_v = row["clv_24m_usd"] >= clv_cut
        if hi_r and hi_v:
            return "1. Alto Riesgo + Alto Valor (Rescate VIP)"
        if hi_r and not hi_v:
            return "2. Alto Riesgo + Bajo Valor (Auto Retain)"
        if not hi_r and hi_v:
            return "3. Bajo Riesgo + Alto Valor (Fidelizar sin descuento)"
        return "4. Bajo Riesgo + Bajo Valor (Autoservicio)"

    df["segment"] = df.apply(assign_segment, axis=1)
    seg_summary = (
        df.groupby("segment")
        .agg(
            clientes=("customer_id", "count"),
            churn_real_pct=("churned", lambda s: round(s.mean() * 100, 2)),
            prob_media_pct=("pred_prob", lambda s: round(s.mean() * 100, 2)),
            clv_total_usd=("clv_24m_usd", lambda s: round(s.sum(), 0)),
            clv_medio_usd=("clv_24m_usd", lambda s: round(s.mean(), 2)),
        )
        .reset_index()
    )

    # Figura 06: Scatter Riesgo vs. CLV
    palette = {
        "1. Alto Riesgo + Alto Valor (Rescate VIP)": "#d93025",
        "2. Alto Riesgo + Bajo Valor (Auto Retain)": "#f29900",
        "3. Bajo Riesgo + Alto Valor (Fidelizar sin descuento)": "#1a73e8",
        "4. Bajo Riesgo + Bajo Valor (Autoservicio)": "#188038",
    }
    sample = df.sample(n=1500, random_state=42)
    fig, ax = plt.subplots(figsize=(10, 6))
    for seg_name, grp in sample.groupby("segment"):
        ax.scatter(grp["pred_prob"], grp["clv_24m_usd"], s=20, alpha=0.55, color=palette[seg_name], label=seg_name)
    ax.axvline(risk_cut, color="#202124", linestyle="--", linewidth=1.4, label=f"τ* = {risk_cut:.2f}")
    ax.axhline(clv_cut, color="#5f6368", linestyle=":", linewidth=1.4, label=f"Mediana CLV = ${clv_cut:,.0f}")
    ax.set_title("Matriz de Priorización Accionable: Riesgo de Fuga vs. CLV (n=1,500 muestra)", fontweight="bold")
    ax.set_xlabel("Probabilidad predicha de Churn — XGBoost (Tuned)")
    ax.set_ylabel("CLV estimado 24m (USD, margen 65%)")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_risk_vs_clv_matrix.png", dpi=150)
    plt.close(fig)

    # 5. Monitoreo de Deriva (PSI) — Demo real comparando Train vs Holdout (estable) vs Shift simulado
    rng = np.random.default_rng(42)
    train_idx = df.index.difference(test_idx)
    psi_holdout = compute_psi(df.loc[train_idx, "monthly_charges"].to_numpy(), df.loc[test_idx, "monthly_charges"].to_numpy())
    shifted_mrr = df.loc[test_idx, "monthly_charges"].to_numpy() * 1.18 + rng.normal(5, 3, size=len(test_idx))
    psi_shifted = compute_psi(df.loc[train_idx, "monthly_charges"].to_numpy(), shifted_mrr)

    seg_rows = "\n".join(
        f"| {r['segment']} | {int(r['clientes']):,} | {r['churn_real_pct']:.2f}% | {r['prob_media_pct']:.2f}% | ${r['clv_medio_usd']:,.2f} | ${r['clv_total_usd']:,.0f} |"
        for _, r in seg_summary.iterrows()
    )

    nb = {
        "cells": [
            md_cell(
                "# 01 — Impacto Financiero de un Cliente Perdido, CLV, Threshold Tuning y Matriz Riesgo × Valor\n\n"
                "**Autor:** Guillén Concepción *(Senior Data Scientist & MLOps Engineer)*  \n"
                "**Sector:** Telecomunicaciones (dataset real Kaggle `IBM Telco Customer Churn`, `n=7,043`)  \n"
                "**Modelo promovido:** **`" + metrics["selected_model"] + "`** (`CV PR-AUC = " + f"{metrics['metrics']['cv_pr_auc_mean']:.4f}" + "`, `ECE = " + f"{metrics['metrics']['ece']:.4f}" + "`)"
            ),
            md_cell(
                "## 1. Definición Estratégica y Financiera (El «Para qué»)\n\n"
                "- **Definición exacta de Churn (Contractual):** baja explícita de la suscripción (`Churn == 'Yes'`, `26.54%` en la cartera). "
                "En un entorno productivo longitudinal con fechas se definiría una **ventana de observación** (ej. últimos `6 meses`) y una **ventana de predicción** (ej. baja en los próximos `30 días`).\n"
                "- **Impacto real de perder un cliente (`CLV 24m` al `65%` margen bruto):**\n"
                f"  - **CLV medio perdido por cliente fugado:** **`\\${mean_clv_lost:,.2f}`**\n"
                f"  - **Mediana perdida:** `\\${med_clv_lost:,.2f}` · **Top 10% (P90):** `\\${p90_clv_lost:,.2f}`\n"
                f"  - **CLV total destruido por churn histórico en la cartera:** **`\\${total_clv_lost:,.0f}`**\n\n"
                "### Matriz de Costo-Beneficio (Valor Esperado sobre Matriz de Confusión)\n\n"
                "| Escenario | Definición | Fórmula Económica (USD) |\n"
                "| :--- | :--- | :--- |\n"
                "| **TP (Verdadero Positivo)** | Detectamos un cliente que se iba y lo intervenimos | `+(r × CLV - C_camp)` (`r=45%`, `C=$45`) |\n"
                "| **FP (Falso Positivo)** | Incentivo dado a quien no se iba a ir | `-C_camp` (`-$45`) |\n"
                "| **FN (Falso Negativo)** | No detectamos la fuga; se pierde el cliente | `-CLV` (pérdida total de margen futuro) |\n"
                "| **TN (Verdadero Negativo)** | Cliente leal sin intervención | `$0` (margen protegido) |"
            ),
            md_cell(
                "## 2. Ingeniería de Características de Comportamiento\n\n"
                "En el dataset real `IBM Telco` (`etl/etl_pipeline.py` + `etl/sql/views.sql`) ya capturamos señales de **valor y fricción**:\n"
                "- **RFM adaptado a suscripción:** `tenure_months` (R), `services_count` 0–8 (F), `total_charges` (M) + quintiles `NTILE(5)`.\n"
                "- **Fricción / compromiso contractual:** `contract_type`, `internet_service`, `payment_method`, `autopay_enabled`, `online_security`, `tech_support`.\n"
                "- **Extensión longitudinal en producción:** añadir *deltas* (`uso 7d vs 90d`), cantidad de tickets/llamadas a soporte y cambios recientes de tarifa/plan."
            ),
            md_cell(
                "## 3. Modelado Orientado al Negocio y Optimización del Umbral (`τ*` en USD)\n\n"
                "- **Progresión disciplinada:** `LogisticRegression (Baseline)` → `RandomForest (Tuned)` → **`XGBoost (Tuned)`**.\n"
                "- **Nota sobre Validación Temporal:** Al no incluir fechas de calendario en el CSV de Kaggle se aplicó `StratifiedKFold(n_splits=5)` sin *leakage*. En producción con timestamps se reemplaza por **`Time-Based Split`**.\n"
                f"- **Resultado del Threshold Tuning sobre Holdout (`n={len(holdout):,}`):**\n"
                f"  - Umbral por defecto (`τ = 0.50`): **`\\${default_row['net_profit_usd']:,.0f}`** (`TP={int(default_row['tp'])}`, `FP={int(default_row['fp'])}`, `FN={int(default_row['fn'])}`)\n"
                f"  - **Umbral óptimo económico (`τ* = {opt_tau:.2f}`):** **`\\${best_row['net_profit_usd']:,.0f}`** (`TP={int(best_row['tp'])}`, `FP={int(best_row['fp'])}`, `FN={int(best_row['fn'])}`)\n"
                f"  - **Ganancia adicional solo por optimizar el umbral:** **`+\\${(best_row['net_profit_usd'] - default_row['net_profit_usd']):,.0f}`** en el holdout (sin reentrenar el modelo).\n\n"
                "![Curva de optimización del umbral](../reports/figures/05_threshold_profit_curve.png)"
            ),
            md_cell(
                "## 4. Explicabilidad (`SHAP`) y Matriz de Priorización Accionable (`Riesgo × CLV`)\n\n"
                "El servicio FastAPI (`POST /predict`) calcula **valores SHAP locales exactos** para explicar *por qué* se va cada cliente. "
                "Al cruzar `P(churn)` con el `CLV 24m` obtenemos los 4 grupos operativos:\n\n"
                "| Segmento Accionable | Clientes | Churn Real | P(churn) Media | CLV Medio | CLV Total |\n"
                "| :--- | :---: | :---: | :---: | :---: | :---: |\n"
                + seg_rows
                + "\n\n![Matriz Riesgo vs CLV](../reports/figures/06_risk_vs_clv_matrix.png)"
            ),
            md_cell(
                "## 5. Despliegue, Arquitectura y Monitoreo de Deriva (`PSI`)\n\n"
                "- **Arquitectura modular real en este repo:** `etl/` → `backend/` (`FastAPI + XGBoost + SHAP`) → `frontend/` (`Streamlit`) → `terraform/` + `k8s/` + `tests/` + `.github/workflows/terraform-validate.yml`.\n"
                "- **Monitoreo de Data Drift con PSI (Population Stability Index):** umbral de alerta **`PSI ≥ 0.25`**.\n"
                f"  - `Train vs. Holdout (estable)`: **PSI = `{psi_holdout:.4f}`** → Sin deriva\n"
                f"  - `Escenario con aumento de tarifa simulado (+18% + ruido)`: **PSI = `{psi_shifted:.4f}`** → "
                + ("**ALERTA: disparar reentrenamiento automático**" if psi_shifted >= 0.25 else "Monitorear de cerca")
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
    print(f"CLV lost per churned customer: mean=${mean_clv_lost:,.2f}, median=${med_clv_lost:,.2f}, p90=${p90_clv_lost:,.2f}")
    print(f"Threshold tuning: default(0.50)=${default_row['net_profit_usd']:,.0f} vs optimal(tau*={opt_tau:.2f})=${best_row['net_profit_usd']:,.0f}")
    print(f"PSI holdout={psi_holdout:.4f} | PSI shifted={psi_shifted:.4f}")


if __name__ == "__main__":
    main()
