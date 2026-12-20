"""Genera el notebook 03_ de Business Analytics & EDA Profundo sobre IBM Telco Customer Churn
con 3 figuras ejecutivas (08, 09, 10) y hallazgos cuantificados en USD reales.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "etl" / "data" / "customers_clean.csv"
FIG_DIR = ROOT / "reports" / "figures"
NB_PATH = ROOT / "notebooks" / "03_business_analytics_eda_profundo.ipynb"


def add_cohort(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    bins = [-1, 5, 17, 35, 120]
    labels = ["0-5m (Onboarding)", "6-17m (Growth)", "18-35m (Mature)", "36m+ (Loyal)"]
    df["tenure_cohort"] = pd.cut(df["tenure_months"], bins=bins, labels=labels)
    return df


def md_cell(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in source.splitlines()]}


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    df = add_cohort(pd.read_csv(CSV_PATH))

    # -------------------------------------------------------------------------
    # Figura 08: Heatmap Contrato x Cohorte + Churn por Pago e Internet
    # -------------------------------------------------------------------------
    piv = df.pivot_table(index="contract_type", columns="tenure_cohort", values="churned", aggfunc="mean", observed=False) * 100
    piv = piv.reindex(["Month-to-month", "One year", "Two year"])

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0, 0.85]})
    im = axes[0].imshow(piv.values, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=65)
    axes[0].set_xticks(range(len(piv.columns)))
    axes[0].set_xticklabels([c.replace(" ", "\n") for c in piv.columns], fontsize=8.5)
    axes[0].set_yticks(range(len(piv.index)))
    axes[0].set_yticklabels(piv.index, fontsize=9)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = piv.values[i, j]
            if not np.isnan(val):
                axes[0].text(j, i, f"{val:.1f}%", ha="center", va="center", color="#111827", fontweight="bold", fontsize=9)
    axes[0].set_title("Churn (%) por Contrato × Cohorte", fontweight="bold")
    fig.colorbar(im, ax=axes[0], shrink=0.8)

    pay = df.groupby("payment_method")["churned"].mean().sort_values(ascending=True) * 100
    axes[1].barh(pay.index, pay.values, color=["#34a853", "#64b5f6", "#fbbc04", "#ea4335"])
    for idx, v in enumerate(pay.values):
        axes[1].text(v + 0.8, idx, f"{v:.1f}%", va="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xlim(0, 56)
    axes[1].set_title("Churn (%) por Método de Pago", fontweight="bold")

    inet = df.groupby("internet_service")["churned"].mean().sort_values(ascending=True) * 100
    axes[2].bar(inet.index, inet.values, color=["#34a853", "#64b5f6", "#ea4335"])
    for idx, v in enumerate(inet.values):
        axes[2].text(idx, v + 1.0, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
    axes[2].set_ylim(0, 52)
    axes[2].set_title("Churn (%) por Internet", fontweight="bold")

    fig.suptitle("Business Analytics — Segmentos Críticos de Fuga (IBM Telco Kaggle · n=7,043)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "08_eda_churn_heatmap_y_cohortes.png", dpi=150)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figura 09: Correlación Spearman + Distribuciones Tenure & MonthlyCharges
    # -------------------------------------------------------------------------
    corr_cols = [
        "tenure_months",
        "monthly_charges",
        "total_charges",
        "services_count",
        "online_security",
        "tech_support",
        "autopay_enabled",
        "paperless_billing",
        "senior_citizen",
        "partner",
        "dependents",
        "churned",
    ]
    corr = df[corr_cols].corr(method="spearman")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), gridspec_kw={"width_ratios": [1.3, 1.0, 1.0]})
    im = axes[0].imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    axes[0].set_xticks(range(len(corr_cols)))
    axes[0].set_xticklabels(corr_cols, rotation=45, ha="right", fontsize=7.5)
    axes[0].set_yticks(range(len(corr_cols)))
    axes[0].set_yticklabels(corr_cols, fontsize=7.5)
    axes[0].set_title("Matriz de Correlación (Spearman)", fontweight="bold")
    fig.colorbar(im, ax=axes[0], shrink=0.8)

    stay = df[df["churned"] == 0]
    gone = df[df["churned"] == 1]

    axes[1].hist(stay["tenure_months"], bins=24, density=True, alpha=0.55, color="#1a73e8", label="Activo (0)")
    axes[1].hist(gone["tenure_months"], bins=24, density=True, alpha=0.6, color="#d93025", label="Fuga (1)")
    axes[1].set_title("Distribución de Antigüedad (meses)", fontweight="bold")
    axes[1].set_xlabel("tenure_months")
    axes[1].legend()

    axes[2].hist(stay["monthly_charges"], bins=24, density=True, alpha=0.55, color="#1a73e8", label="Activo (0)")
    axes[2].hist(gone["monthly_charges"], bins=24, density=True, alpha=0.6, color="#d93025", label="Fuga (1)")
    axes[2].set_title("Distribución de Cargo Mensual (USD)", fontweight="bold")
    axes[2].set_xlabel("monthly_charges")
    axes[2].legend()

    fig.suptitle("Diagnóstico Estadístico: Correlaciones y Bimodalidad por Estado de Fuga", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "09_eda_correlacion_y_distribuciones.png", dpi=150)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figura 10: Revenue Leakage (MRR perdido USD) + Efecto Protector de Soporte
    # -------------------------------------------------------------------------
    leak = (
        df[df["churned"] == 1]
        .groupby(["contract_type", "internet_service"])["monthly_charges"]
        .sum()
        .reset_index()
    )
    leak["segment"] = leak["contract_type"] + " | " + leak["internet_service"]
    leak = leak.sort_values("monthly_charges", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    axes[0].barh(leak["segment"], leak["monthly_charges"], color="#d93025", alpha=0.85)
    for idx, v in enumerate(leak["monthly_charges"].values):
        axes[0].text(v + 800, idx, f"${v:,.0f}/m", va="center", fontsize=8.5, fontweight="bold")
    axes[0].set_xlim(0, leak["monthly_charges"].max() * 1.22)
    axes[0].set_title("Fuga de MRR Mensual Real (USD) por Segmento", fontweight="bold")
    axes[0].set_xlabel("MRR perdido cada mes (USD)")

    # Efecto protector de OnlineSecurity & TechSupport
    prot_labels = ["Sin Seguridad\nni Soporte", "Solo\nOnlineSecurity", "Solo\nTechSupport", "Ambos\n(Sec + Tech)"]
    prot_rates = [
        df[(df["online_security"] == 0) & (df["tech_support"] == 0)]["churned"].mean() * 100,
        df[(df["online_security"] == 1) & (df["tech_support"] == 0)]["churned"].mean() * 100,
        df[(df["online_security"] == 0) & (df["tech_support"] == 1)]["churned"].mean() * 100,
        df[(df["online_security"] == 1) & (df["tech_support"] == 1)]["churned"].mean() * 100,
    ]
    axes[1].bar(prot_labels, prot_rates, color=["#ea4335", "#fbbc04", "#64b5f6", "#34a853"])
    for idx, v in enumerate(prot_rates):
        axes[1].text(idx, v + 0.9, f"{v:.1f}%", ha="center", fontsize=9.5, fontweight="bold")
    axes[1].set_ylim(0, max(prot_rates) * 1.2)
    axes[1].set_title("Efecto Retención de Bundling (Seguridad + Soporte)", fontweight="bold")
    axes[1].set_ylabel("Tasa de Fuga (%)")

    fig.suptitle("Revenue Leakage (USD) y Palancas de Producto para Retención", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "10_eda_mrr_revenue_leakage_y_servicios.png", dpi=150)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Tablas ejecutivas para el notebook 03_
    # -------------------------------------------------------------------------
    total_mrr_lost = float(gone["monthly_charges"].sum())
    mtm_fiber_lost = float(df[(df["churned"] == 1) & (df["contract_type"] == "Month-to-month") & (df["internet_service"] == "Fiber optic")]["monthly_charges"].sum())
    mtm_fiber_share = mtm_fiber_lost / total_mrr_lost * 100.0

    grouped_churn = (
        df.groupby("churned")[["tenure_months", "services_count", "monthly_charges", "total_charges", "autopay_enabled"]]
        .agg(["mean", "median"])
        .round(2)
    )
    tbl_churn = (
        "| Variable | Activos (Mean / Med) | Fugados (Mean / Med) | Lectura |\n"
        "| :--- | :---: | :---: | :--- |\n"
        f"| `tenure_months` | {grouped_churn.loc[0, ('tenure_months','mean')]:.1f} / {grouped_churn.loc[0, ('tenure_months','median')]:.1f} | {grouped_churn.loc[1, ('tenure_months','mean')]:.1f} / {grouped_churn.loc[1, ('tenure_months','median')]:.1f} | Clientes fugados duran ~2.1× menos |\n"
        f"| `monthly_charges` | ${grouped_churn.loc[0, ('monthly_charges','mean')]:.2f} / ${grouped_churn.loc[0, ('monthly_charges','median')]:.2f} | ${grouped_churn.loc[1, ('monthly_charges','mean')]:.2f} / ${grouped_churn.loc[1, ('monthly_charges','median')]:.2f} | Ticket alto presiona sensibilidad al precio |\n"
        f"| `total_charges` | ${grouped_churn.loc[0, ('total_charges','mean')]:.0f} / ${grouped_churn.loc[0, ('total_charges','median')]:.0f} | ${grouped_churn.loc[1, ('total_charges','mean')]:.0f} / ${grouped_churn.loc[1, ('total_charges','median')]:.0f} | Menor LTV realizado por salida temprana |\n"
        f"| `services_count` | {grouped_churn.loc[0, ('services_count','mean')]:.2f} / {grouped_churn.loc[0, ('services_count','median')]:.1f} | {grouped_churn.loc[1, ('services_count','mean')]:.2f} / {grouped_churn.loc[1, ('services_count','median')]:.1f} | Más servicios reduce ligeramente la salida |\n"
        f"| `autopay_enabled` | {grouped_churn.loc[0, ('autopay_enabled','mean')]*100:.1f}% | {grouped_churn.loc[1, ('autopay_enabled','mean')]*100:.1f}% | Fuerte efecto protector del pago automático |"
    )

    bundling = df.groupby("services_count").agg(
        clientes=("customer_id", "count"),
        churn_pct=("churned", lambda s: round(s.mean() * 100, 2)),
        mrr_medio=("monthly_charges", lambda s: round(s.mean(), 2)),
    ).reset_index()
    tbl_bundling = (
        "| Servicios activos (`0–8`) | Clientes | Churn (%) | MRR Medio |\n"
        "| :---: | :---: | :---: | :---: |\n"
        + "\n".join(f"| {int(r['services_count'])} | {int(r['clientes']):,} | {r['churn_pct']:.2f}% | ${r['mrr_medio']:.2f} |" for _, r in bundling.iterrows())
    )

    nb = {
        "cells": [
            md_cell(
                "# 03 — Business Analytics & EDA Profundo: Dónde se Pierde el Ingreso (`IBM Telco Kaggle`)\n\n"
                "**Autor:** Guillén Concepción *(Senior Data Scientist & MLOps Engineer)*  \n"
                "**Dataset Real:** `IBM Telco Customer Churn` (Kaggle, `n=7,043`, `MRR total = $456,116.60`, **`MRR mensual perdido = $" + f"{total_mrr_lost:,.2f}" + "`**)"
            ),
            md_cell(
                "## 1. Perfil Comparativo: Clientes Activos vs. Fugados\n\n"
                + tbl_churn
            ),
            md_cell(
                "## 2. Heatmap de Riesgo (`Contrato × Cohorte`), Método de Pago e Internet\n\n"
                "![Heatmap churn y cohortes](../reports/figures/08_eda_churn_heatmap_y_cohortes.png)\n\n"
                "- El **punto caliente** absoluto es `Month-to-month` en **`0-5m (Onboarding)`**.\n"
                "- **`Electronic check`** concentra una tasa de fuga desproporcionadamente superior a los pagos automáticos (`Bank transfer` / `Credit card`).\n"
                "- **`Fiber optic`** pierde clientes mucho más rápido que `DSL` o `No internet` (posible combinación de mayor precio + expectativas de calidad)."
            ),
            md_cell(
                "## 3. Diagnóstico Estadístico: Correlación Spearman y Distribuciones\n\n"
                "![Correlación y distribuciones](../reports/figures/09_eda_correlacion_y_distribuciones.png)\n\n"
                "- **Multicolinealidad detectada:** `tenure_months` y `total_charges` presentan fuerte correlación positiva (esperable en contratos recurrentes), lo que justifica regularización en el modelo lineal y explica por qué `XGBoost` maneja mejor las interacciones.\n"
                "- **Bimodalidad de `tenure_months`:** el pico agudo en los primeros `1–5` meses confirma que el churn es principalmente un **problema de onboarding temprano**."
            ),
            md_cell(
                "## 4. Revenue Leakage en Dólares Reales y Efecto de *Bundling*\n\n"
                f"**Hallazgo de alto impacto para CFO/CRO:** solo el segmento **`Month-to-month | Fiber optic`** genera "
                f"**`\\${mtm_fiber_lost:,.2f}/mes`** de fuga — equivalente al **`{mtm_fiber_share:.1f}%` de TODO el MRR perdido de la empresa** (`\\${total_mrr_lost:,.2f}/mes`).\n\n"
                "![MRR Revenue Leakage y Servicios](../reports/figures/10_eda_mrr_revenue_leakage_y_servicios.png)\n\n"
                "### Tabla de Bundling (`services_count` vs. Churn y MRR)\n\n"
                + tbl_bundling
                + "\n\n**Implicación de producto:** los clientes con **`OnlineSecurity` + `TechSupport`** combinados reducen drásticamente la fuga respecto a quienes no tienen ninguno, respaldando el *bundling* como palanca de retención no basada únicamente en descuentos."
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
    print(f"Generated 3 figures and {NB_PATH}")
    print(f"Total MRR lost/month: ${total_mrr_lost:,.2f}")
    print(f"Month-to-month | Fiber optic MRR lost: ${mtm_fiber_lost:,.2f} ({mtm_fiber_share:.1f}% of all lost MRR)")
    print(f"Protection rates (None, Sec, Tech, Both): {[round(x, 1) for x in prot_rates]}")


if __name__ == "__main__":
    main()
