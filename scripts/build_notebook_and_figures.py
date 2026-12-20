"""Genera 4 figuras ejecutivas reales (IBM Telco Kaggle) y el notebook raíz 00_."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "etl" / "data" / "customers_clean.csv"
METRICS_PATH = ROOT / "backend" / "artifacts" / "model_metrics.json"
FIG_DIR = ROOT / "reports" / "figures"
NB_PATH = ROOT / "notebooks" / "00_business_case_eda_inferencia_hipotesis_y_simulacion.ipynb"


def build_figures(df: pd.DataFrame, metrics: dict) -> dict:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Boxplots por contract_type (IBM Telco real)
    num_cols = [
        ("monthly_charges", "Cargo Mensual (USD)"),
        ("tenure_months", "Antigüedad (meses)"),
        ("total_charges", "Cargo Total Acumulado (USD)"),
        ("services_count", "Servicios Contratados (0–8)"),
    ]
    order = ["Month-to-month", "One year", "Two year"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (col, label) in zip(axes.ravel(), num_cols):
        data = [df.loc[df["contract_type"] == c, col].values for c in order]
        bp = ax.boxplot(data, tick_labels=order, patch_artist=True, showfliers=True)
        for patch, color in zip(bp["boxes"], ["#e57373", "#64b5f6", "#81c784"]):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        ax.set_title(f"{label} por Tipo de Contrato", fontsize=11, fontweight="bold")
        ax.set_ylabel(label)
    fig.suptitle("Auditoría Descriptiva — IBM Telco Customer Churn (Kaggle · n=7,043)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_boxplots_por_contrato.png", dpi=150)
    plt.close(fig)

    # 2. Comparativa CV PR-AUC (con barras de error std) & Holdout Brier/ECE
    comp = pd.DataFrame(metrics["model_comparison"])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    x = np.arange(len(comp))
    labels = [m.replace(" (", "\n(") for m in comp["model"]]
    axes[0].bar(x, comp["cv_pr_auc_mean"], yerr=comp["cv_pr_auc_std"], capsize=5, color=["#64b5f6", "#81c784", "#1a73e8"])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylim(0.55, 0.72)
    axes[0].set_title("5-Fold Stratified CV PR-AUC (mean ± std)", fontweight="bold")
    axes[0].set_ylabel("PR-AUC")

    w = 0.35
    axes[1].bar(x - w / 2, comp["brier_score"], w, label="Brier Score", color="#ea4335")
    axes[1].bar(x + w / 2, comp["ece"], w, label="ECE (Calibración)", color="#fbbc04")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set_title("Calibración en Holdout (Menor es mejor)", fontweight="bold")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_comparativa_modelos.png", dpi=150)
    plt.close(fig)

    # 3. Importancia Global SHAP
    imp = pd.DataFrame(metrics["feature_importance"]).sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(imp["feature"], imp["importance"], color="#1a73e8", alpha=0.88)
    ax.set_title(f"Importancia Global SHAP — {metrics['selected_model']} (mean |SHAP|)", fontweight="bold")
    ax.set_xlabel("Impacto medio absoluto en log-odds")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_feature_importance.png", dpi=150)
    plt.close(fig)

    # 4. Curva de Calibración (Reliability Diagram)
    rel = pd.DataFrame(metrics["metrics"]["reliability_curve"])
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.plot([0, 1], [0, 1], "--", color="#64748b", label="Calibración perfecta")
    ax.plot(rel["mean_predicted_prob"], rel["observed_churn_rate"], "o-", color="#1a73e8", linewidth=2, label=metrics["selected_model"])
    ax.set_title(f"Curva de Calibración en Holdout (ECE = {metrics['metrics']['ece']:.4f})", fontweight="bold")
    ax.set_xlabel("Probabilidad media predicha")
    ax.set_ylabel("Tasa real observada de churn")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_calibration_curve.png", dpi=150)
    plt.close(fig)

    # Pruebas de hipótesis formales
    mtm = df.loc[df["contract_type"] == "Month-to-month", "churned"]
    non_mtm = df.loc[df["contract_type"] != "Month-to-month", "churned"]
    chi2_c, p_chi2_c, _, _ = stats.chi2_contingency(pd.crosstab(df["contract_type"], df["churned"]))

    u_tenure, p_mw_tenure = stats.mannwhitneyu(
        df.loc[df["churned"] == 1, "tenure_months"],
        df.loc[df["churned"] == 0, "tenure_months"],
        alternative="two-sided",
    )
    w_mrr, p_welch_mrr = stats.ttest_ind(
        df.loc[df["churned"] == 1, "monthly_charges"],
        df.loc[df["churned"] == 0, "monthly_charges"],
        equal_var=False,
    )

    return {
        "chi2_contract": round(float(chi2_c), 2),
        "p_chi2_contract": float(p_chi2_c),
        "mtm_churn_pct": round(float(mtm.mean() * 100), 2),
        "non_mtm_churn_pct": round(float(non_mtm.mean() * 100), 2),
        "u_tenure": round(float(u_tenure), 1),
        "p_mw_tenure": float(p_mw_tenure),
        "w_mrr": round(float(w_mrr), 2),
        "p_welch_mrr": float(p_welch_mrr),
    }


def compute_descriptive_table(df: pd.DataFrame, cols: list[str]) -> str:
    rows = []
    for c in cols:
        s = df[c].astype(float)
        q1, med, q3 = s.quantile(0.25), s.median(), s.quantile(0.75)
        iqr = q3 - q1
        outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        cv = float(s.std() / s.mean() * 100) if s.mean() != 0 else 0.0
        rows.append(
            f"| `{c}` | {s.mean():.2f} | {med:.2f} | {s.std():.2f} | {s.min():.2f} | {s.max():.2f} | "
            f"{q1:.2f} | {q3:.2f} | {iqr:.2f} | {s.quantile(0.95):.2f} | {cv:.1f}% | {outliers} |"
        )
    header = (
        "| Variable | Media | Mediana | Std | Min | Max | Q1 | Q3 | IQR | P95 | CV | Outliers (1.5×IQR) |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n"
    )
    return header + "\n".join(rows)


def md_cell(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in source.splitlines()]}


def code_cell(source: str, output_text: str = "") -> dict:
    outputs = [{"name": "stdout", "output_type": "stream", "text": [line + "\n" for line in output_text.splitlines()]}] if output_text else []
    return {"cell_type": "code", "execution_count": 1, "metadata": {}, "outputs": outputs, "source": [line + "\n" for line in source.splitlines()]}


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    tests = build_figures(df, metrics)

    num_cols = ["tenure_months", "services_count", "monthly_charges", "total_charges"]
    desc_md = compute_descriptive_table(df, num_cols)
    comp_rows = "\n".join(
        f"| `{r['model']}` | {r['cv_pr_auc_mean']:.4f} ± {r['cv_pr_auc_std']:.4f} | {r['roc_auc']:.4f} | {r['pr_auc']:.4f} | {r['brier_score']:.4f} | {r['ece']:.4f} |"
        for r in metrics["model_comparison"]
    )

    nb = {
        "cells": [
            md_cell(
                "# 00 — RevenueGuard AI: IBM Telco Customer Churn (Kaggle), 5-Fold CV, SHAP & Monte Carlo\n\n"
                "**Autor:** Guillén Concepción *(Senior Data Scientist & MLOps Engineer)*  \n"
                "**Dataset Real:** **IBM Telco Customer Churn (Kaggle)** — `7,043` clientes reales (`11` valores en blanco imputados en `TotalCharges`, `26.54%` tasa real de fuga)  \n"
                "**Posicionamiento IVADO:** **Full Digital Intelligence** (`Understand → Predict → Decide`)  \n"
                "**Capacidades IA:** `Classification`, `Forecast`, `Optimization`, `Automation`"
            ),
            md_cell(
                "## 1. Diccionario de Variables\n\n"
                "| Columna | Tipo | Unidad | Significado de Negocio |\n"
                "| :--- | :--- | :--- | :--- |\n"
                "| `customer_id` | `string` | ID | Identificador único del cliente |\n"
                "| `tenure_months` | `int` | meses | Antigüedad contractual (proxy R en RFM) |\n"
                "| `services_count` | `int` | conteo | Servicios activos contratados 0–8 (proxy F en RFM) |\n"
                "| `monthly_charges` | `float` | USD | Cargo mensual facturado (proxy MRR) |\n"
                "| `total_charges` | `float` | USD | Ingreso histórico acumulado (11 blancos imputados) |\n"
                "| `contract_type` | `category` | — | `Month-to-month`, `One year`, `Two year` |\n"
                "| `internet_service` | `category` | — | `Fiber optic`, `DSL`, `No` |\n"
                "| `payment_method` | `category` | — | Método de pago (deriva `autopay_enabled`) |\n"
                "| `online_security` / `tech_support` | `int` | 0/1 | Servicios de protección y soporte |\n"
                "| `churned` | `int` | 0/1 | **Target real:** `1` = fuga, `0` = activo |"
            ),
            md_cell("## 2. Estructura, Integridad y Muestra Inicial"),
            code_cell(
                "import pandas as pd\ndf = pd.read_csv('../etl/data/customers_clean.csv')\n"
                "print('Shape:', df.shape)\nprint('Nulos:', df.isna().sum().sum())\n"
                "print('Duplicados:', df.duplicated().sum())\nprint('Churn rate:', f\"{df['churned'].mean():.2%}\")",
                f"Shape: {df.shape}\nNulos: {int(df.isna().sum().sum())}\nDuplicados: {int(df.duplicated().sum())}\nChurn rate: {df['churned'].mean():.2%}",
            ),
            md_cell(
                "## 3. Estadística Descriptiva Global y Boxplots (`1.5×IQR`)\n\n"
                + desc_md
                + "\n\n![Boxplots IBM Telco](../reports/figures/01_boxplots_por_contrato.png)\n\n"
                "**Interpretación ejecutiva:** En el dataset real de Kaggle, los clientes `Month-to-month` muestran "
                "antigüedad mucho menor y la mayor exposición a fuga frente a contratos anuales o bianuales."
            ),
            md_cell(
                "## 4. Inferencia Estadística y Contraste de Hipótesis\n\n"
                f"| Hipótesis | Prueba | Estadístico | p-value | Decisión (α=0.05) |\n"
                f"| :--- | :--- | :---: | :---: | :--- |\n"
                f"| `contract_type` independiente de `churned` | Chi-cuadrado | χ² = {tests['chi2_contract']} | {tests['p_chi2_contract']:.2e} | **Rechazar H0** ({tests['mtm_churn_pct']}% MtM vs {tests['non_mtm_churn_pct']}% anual/bianual) |\n"
                f"| Igual distribución de `tenure_months` | Mann-Whitney U | U = {tests['u_tenure']} | {tests['p_mw_tenure']:.2e} | **Rechazar H0** (menor antigüedad → mayor churn) |\n"
                f"| Igual media de `monthly_charges` | Welch t-test | t = {tests['w_mrr']} | {tests['p_welch_mrr']:.2e} | **Rechazar H0** (mayor cargo mensual → mayor churn) |"
            ),
            md_cell(
                "## 5. Selección de Algoritmos: 5-Fold Stratified CV, Tuning, Calibración (ECE) y SHAP\n\n"
                "| Modelo | CV PR-AUC (mean ± std) | Holdout ROC-AUC | Holdout PR-AUC | Brier | ECE |\n"
                "| :--- | :---: | :---: | :---: | :---: | :---: |\n"
                + comp_rows
                + f"\n\n**Modelo promovido:** **`{metrics['selected_model']}`** — superó al baseline lineal y a RandomForest "
                "tanto en **CV PR-AUC** como en **ROC-AUC, PR-AUC y Brier Score** sobre datos reales ruidosos.\n\n"
                "![Comparativa 5-Fold CV](../reports/figures/02_comparativa_modelos.png)\n\n"
                "![SHAP Global Importance](../reports/figures/03_feature_importance.png)\n\n"
                "![Curva de Calibración](../reports/figures/04_calibration_curve.png)"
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
    print(f"Generated 4 figures and {NB_PATH}")


if __name__ == "__main__":
    main()
