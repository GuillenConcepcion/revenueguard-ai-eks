"""Genera el notebook 03_ de Business Analytics & EDA Profundo sobre IBM Telco Customer Churn
con 6 figuras ejecutivas (08–13: heatmaps, Spearman/Pearson, boxplots, supervivencia, Pareto)
y 3 capítulos de storytelling ejecutivo cuantificados en USD reales.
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
    stay = df[df["churned"] == 0]
    gone = df[df["churned"] == 1]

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
        gone.groupby(["contract_type", "internet_service"])["monthly_charges"]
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

    prot_labels = ["Sin Seguridad\nni Soporte", "Solo\nOnlineSecurity", "Solo\nTechSupport", "Ambos\n(Sec + Tech)"]
    prot_rates = [
        float(df[(df["online_security"] == 0) & (df["tech_support"] == 0)]["churned"].mean() * 100),
        float(df[(df["online_security"] == 1) & (df["tech_support"] == 0)]["churned"].mean() * 100),
        float(df[(df["online_security"] == 0) & (df["tech_support"] == 1)]["churned"].mean() * 100),
        float(df[(df["online_security"] == 1) & (df["tech_support"] == 1)]["churned"].mean() * 100),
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
    # Figura 11: Boxplots comparativos por Estado de Fuga (Activos vs. Fugados)
    # -------------------------------------------------------------------------
    bp_specs = [
        ("tenure_months", "Antigüedad (meses)"),
        ("monthly_charges", "Cargo Mensual (USD)"),
        ("total_charges", "Cargo Total Acumulado (USD)"),
        ("services_count", "Servicios Activos (0–8)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    for ax, (col, label) in zip(axes.ravel(), bp_specs):
        bp = ax.boxplot(
            [stay[col].values, gone[col].values],
            tick_labels=["Activo (churned=0)", "Fuga (churned=1)"],
            patch_artist=True,
            showmeans=True,
            meanprops={"marker": "D", "markerfacecolor": "#ffffff", "markeredgecolor": "#111827", "markersize": 6},
        )
        for patch, color in zip(bp["boxes"], ["#64b5f6", "#e57373"]):
            patch.set_facecolor(color)
            patch.set_alpha(0.78)
        med_0, med_1 = stay[col].median(), gone[col].median()
        ax.set_title(f"{label}  (Med: {med_0:,.1f} vs {med_1:,.1f})", fontweight="bold")
        ax.set_ylabel(label)
    fig.suptitle("Boxplots Comparativos: Activos vs. Fugados (◇ = media, línea = mediana, outliers 1.5×IQR)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "11_eda_boxplots_por_churn.png", dpi=150)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figura 12: Correlación Directa con Target (Spearman vs Pearson) + Heatmap Anotado
    # -------------------------------------------------------------------------
    feat_only = [c for c in corr_cols if c != "churned"]
    sp_t = df[corr_cols].corr(method="spearman")["churned"].drop("churned").sort_values()
    pe_t = df[corr_cols].corr(method="pearson")["churned"].drop("churned").reindex(sp_t.index)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), gridspec_kw={"width_ratios": [0.95, 1.25]})
    y_pos = np.arange(len(sp_t))
    axes[0].barh(y_pos - 0.18, sp_t.values, height=0.35, color="#1a73e8", label="Spearman")
    axes[0].barh(y_pos + 0.18, pe_t.values, height=0.35, color="#34a853", alpha=0.85, label="Pearson")
    axes[0].axvline(0, color="#202124", linewidth=1)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(sp_t.index, fontsize=8.5)
    axes[0].set_title("Correlación de cada Variable con Churn", fontweight="bold")
    axes[0].set_xlabel("Coeficiente de correlación")
    axes[0].legend()

    core_cols = ["tenure_months", "monthly_charges", "total_charges", "services_count", "autopay_enabled", "online_security", "tech_support", "churned"]
    cmat = df[core_cols].corr(method="spearman").values
    mask = np.triu(np.ones_like(cmat, dtype=bool), k=1)
    cmat_masked = np.where(mask, np.nan, cmat)
    im = axes[1].imshow(cmat_masked, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    axes[1].set_xticks(range(len(core_cols)))
    axes[1].set_xticklabels(core_cols, rotation=35, ha="right", fontsize=8)
    axes[1].set_yticks(range(len(core_cols)))
    axes[1].set_yticklabels(core_cols, fontsize=8)
    for i in range(len(core_cols)):
        for j in range(len(core_cols)):
            if not mask[i, j]:
                axes[1].text(j, i, f"{cmat[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="#111827")
    axes[1].set_title("Heatmap Triangular Anotado (Spearman — Multicolinealidad)", fontweight="bold")
    fig.colorbar(im, ax=axes[1], shrink=0.8)

    fig.suptitle("Análisis de Correlación Profundo: Señales de Fuga y Colinealidad", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "12_eda_correlacion_target_y_multicolinealidad.png", dpi=150)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figura 13: Storytelling Ejecutivo — Curva de Retención + Pareto 80/20 MRR
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    colors = {"Month-to-month": "#d93025", "One year": "#1a73e8", "Two year": "#188038"}
    for c_type in ["Month-to-month", "One year", "Two year"]:
        sub = df[df["contract_type"] == c_type]
        bins = list(range(0, 73, 6))
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            grp = sub[(sub["tenure_months"] >= lo) & (sub["tenure_months"] < hi)]
            if len(grp) >= 10:
                xs.append((lo + hi) / 2.0)
                ys.append((1.0 - grp["churned"].mean()) * 100.0)
        axes[0].plot(xs, ys, "o-", linewidth=2.5, color=colors[c_type], label=c_type)
    axes[0].axvspan(0, 6, color="#d93025", alpha=0.08, label="Zona crítica (0–6m)")
    axes[0].set_ylim(25, 103)
    axes[0].set_xlabel("Antigüedad del cliente (meses)")
    axes[0].set_ylabel("Tasa de retención observada (%)")
    axes[0].set_title("Historia 1: El Acantilado de los Primeros 6 Meses", fontweight="bold")
    axes[0].legend(fontsize=8.5)

    # Pareto 80/20 de MRR perdido por segmento
    leak_desc = leak.sort_values("monthly_charges", ascending=False).reset_index(drop=True)
    leak_desc["cum_pct"] = leak_desc["monthly_charges"].cumsum() / leak_desc["monthly_charges"].sum() * 100.0
    x_p = np.arange(len(leak_desc))
    ax_p = axes[1]
    ax_p.bar(x_p, leak_desc["monthly_charges"], color="#d93025", alpha=0.82)
    ax_p.set_xticks(x_p)
    ax_p.set_xticklabels([s.replace(" | ", "\n") for s in leak_desc["segment"]], rotation=25, ha="right", fontsize=7.2)
    ax_p.set_ylabel("MRR perdido mensual (USD)", color="#b91c1c")
    ax_p2 = ax_p.twinx()
    ax_p2.plot(x_p, leak_desc["cum_pct"], "o-", color="#111827", linewidth=2)
    ax_p2.axhline(80, color="#1a73e8", linestyle="--", linewidth=1.2)
    ax_p2.set_ylim(0, 110)
    ax_p2.set_ylabel("% Acumulado del MRR perdido", color="#111827")
    ax_p.set_title("Historia 2: Pareto 80/20 de Fuga de Ingresos (MRR)", fontweight="bold")

    fig.suptitle("Data Storytelling Ejecutivo: Dónde Actuar Primero para Proteger el Margen", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "13_eda_storytelling_retencion_y_pareto.png", dpi=150)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Tablas ejecutivas + 3 capítulos de storytelling
    # -------------------------------------------------------------------------
    total_mrr_lost = float(gone["monthly_charges"].sum())
    mtm_fiber_lost = float(gone[(gone["contract_type"] == "Month-to-month") & (gone["internet_service"] == "Fiber optic")]["monthly_charges"].sum())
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
        f"| `services_count` | {grouped_churn.loc[0, ('services_count','mean')]:.2f} / {grouped_churn.loc[0, ('services_count','median')]:.1f} | {grouped_churn.loc[1, ('services_count','mean')]:.2f} / {grouped_churn.loc[1, ('services_count','median')]:.1f} | Más servicios reduce la fricción de salida |\n"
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
                "# 03 — Business Analytics, EDA Profundo & Data Storytelling (`IBM Telco Kaggle`)\n\n"
                "**Autor:** Guillén Concepción *(Senior Data Scientist & MLOps Engineer)*  \n"
                "**Dataset Real:** `IBM Telco Customer Churn` (Kaggle, `n=7,043`, `MRR total = $456,116.60`, **`MRR mensual perdido = $" + f"{total_mrr_lost:,.2f}" + "`**)"
            ),
            md_cell("## 1. Perfil Comparativo: Clientes Activos vs. Fugados\n\n" + tbl_churn),
            md_cell(
                "## 2. Boxplots Comparativos (`Activos vs. Fugados`, regla `1.5×IQR`)\n\n"
                "![Boxplots por estado de fuga](../reports/figures/11_eda_boxplots_por_churn.png)\n\n"
                "- **Separación clara en `tenure_months`:** la mediana de clientes que abandonan es drásticamente inferior a la de los activos.\n"
                "- **Asimetría opuesta en `monthly_charges`:** los clientes fugados se concentran en el tramo de **mayor precio**."
            ),
            md_cell(
                "## 3. Correlaciones Profundas (Spearman vs. Pearson + Heatmap Triangular Anotado)\n\n"
                "![Correlación target y multicolinealidad](../reports/figures/12_eda_correlacion_target_y_multicolinealidad.png)\n\n"
                "- **Multicolinealidad confirmada:** `tenure_months` y `total_charges` presentan correlación muy alta (`Spearman`), justificando regularización en modelos lineales y uso de árboles (`XGBoost`).\n"
                "- **Mayor señal negativa con churn:** antigüedad (`tenure_months`), `online_security`, `tech_support` y `autopay_enabled`."
            ),
            md_cell(
                "## 4. Heatmap de Riesgo (`Contrato × Cohorte`), Pago e Internet\n\n"
                "![Heatmap churn y cohortes](../reports/figures/08_eda_churn_heatmap_y_cohortes.png)\n\n"
                "![Correlación y distribuciones](../reports/figures/09_eda_correlacion_y_distribuciones.png)"
            ),
            md_cell(
                "## 5. Data Storytelling Ejecutivo: 3 Historias para la Gerencia\n\n"
                "![Storytelling retención y Pareto](../reports/figures/13_eda_storytelling_retencion_y_pareto.png)\n\n"
                "### Historia 1 — *El Acantilado de los Primeros 6 Meses*\n"
                "En `0–5m (Onboarding)` abandona el **`54.27%`** de los clientes. Si el equipo comercial solo actúa después de los 6 meses, ya perdió la mayoría de las cuentas antes de amortizar el costo de adquisición (CAC). **Acción:** programa de bienvenida + revisión de instalación en los días `15`, `30` y `60`.\n\n"
                "### Historia 2 — *La Trampa de la Fibra Óptica Mensual (`72.2%` del MRR perdido)*\n"
                f"El principio de Pareto se cumple con dureza: solo **`Month-to-month | Fiber optic`** pierde **`\\${mtm_fiber_lost:,.2f}/mes`** "
                f"(**`{mtm_fiber_share:.1f}%`** de los `\\${total_mrr_lost:,.2f}/mes` que se fugan en toda la empresa). **Acción:** concentrar el presupuesto de migración anual + Autopay ahí primero.\n\n"
                "### Historia 3 — *El Escudo del Bundling (`33.4% → 9.0%`)*\n"
                "Los clientes sin `OnlineSecurity` ni `TechSupport` fugan al **`33.4%`**, mientras que quienes tienen **ambos** solo fugan al **`9.0%`** (**3.7× menos riesgo**). **Acción:** ofrecer paquetes de soporte/seguridad como alternativa a recortar precio.\n\n"
                "![MRR Revenue Leakage y Servicios](../reports/figures/10_eda_mrr_revenue_leakage_y_servicios.png)\n\n"
                "### Tabla de Bundling (`services_count` vs. Churn y MRR)\n\n" + tbl_bundling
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
    print(f"Generated 6 figures (08-13) and {NB_PATH}")


if __name__ == "__main__":
    main()
