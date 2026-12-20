"""Checklist auditable de publicación para proyectos Data Science / MLOps (Guillén Concepción)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_FILES = [
    "README.md",
    "notebooks/00_business_case_eda_inferencia_hipotesis_y_simulacion.ipynb",
    "notebooks/01_impacto_financiero_clv_y_segmentacion_accionable.ipynb",
    "notebooks/02_estrategias_desbalance_y_calibracion_probabilistica.ipynb",
    "notebooks/03_business_analytics_eda_profundo.ipynb",
    "docs/banner.jpg",
    "docs/demo.mp4",
    "docs/demo.gif",
    "docs/RECRUITER_AND_DS_STRATEGY.md",
    "docs/EXECUTIVE_ACTION_PLAN.md",
    "docs/ARCHITECTURE_AND_ROADMAP.md",
    "docs/architecture.canvas",
    "docs/canvas.html",
    "reports/figures/01_boxplots_por_contrato.png",
    "reports/figures/02_comparativa_modelos.png",
    "reports/figures/03_feature_importance.png",
    "reports/figures/04_calibration_curve.png",
    "reports/figures/05_threshold_profit_curve.png",
    "reports/figures/06_risk_vs_clv_matrix.png",
    "reports/figures/07_imbalance_strategies_comparison.png",
    "reports/figures/08_eda_churn_heatmap_y_cohortes.png",
    "reports/figures/09_eda_correlacion_y_distribuciones.png",
    "reports/figures/10_eda_mrr_revenue_leakage_y_servicios.png",
    "reports/figures/11_eda_boxplots_por_churn.png",
    "reports/figures/12_eda_correlacion_target_y_multicolinealidad.png",
    "reports/figures/13_eda_storytelling_retencion_y_pareto.png",
    "etl/Dockerfile",
    "etl/data/telco_churn_raw.csv",
    "etl/etl_pipeline.py",
    "tests/test_api_and_etl.py",
    "etl/sql/views.sql",
    "backend/train.py",
    "backend/app/main.py",
    "backend/artifacts/churn_model.joblib",
    "backend/artifacts/model_metrics.json",
    "backend/artifacts/registry.json",
    "backend/mlops_registry.py",
    "monitoring/prometheus.yml",
    "monitoring/alerts.yml",
    "monitoring/grafana/dashboards/revenueguard.json",
    "tests/test_mlops_phase5.py",
    "frontend/app.py",
    "docker-compose.yml",
    ".github/workflows/terraform-validate.yml",
]

README_KEYWORDS = [
    "Motivación",
    "Objetivo de Negocio",
    "Understand",
    "Predict",
    "Decide",
    "Matriz de Selección de Algoritmos",
    "RECRUITER_AND_DS_STRATEGY.md",
    "EXECUTIVE_ACTION_PLAN.md",
    "ARCHITECTURE_AND_ROADMAP.md",
    "canvas.html",
]


def main() -> int:
    fails = 0
    passes = 0

    def check(label: str, ok: bool, detail: str = "") -> None:
        nonlocal fails, passes
        if ok:
            passes += 1
            print(f"[PASS] {label}" + (f" ({detail})" if detail else ""))
        else:
            fails += 1
            print(f"[FAIL] {label}" + (f" ({detail})" if detail else ""))

    for rel in REQUIRED_FILES:
        check(f"Exists: {rel}", (ROOT / rel).exists())

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for kw in README_KEYWORDS:
        check(f"README contains '{kw}'", kw in readme)

    metrics = json.loads((ROOT / "backend/artifacts/model_metrics.json").read_text(encoding="utf-8"))
    check("model_metrics.json has selected_model", bool(metrics.get("selected_model")), metrics.get("selected_model", ""))
    check("model_metrics.json has >=3 compared models", len(metrics.get("model_comparison", [])) >= 3)

    canvas = json.loads((ROOT / "docs/architecture.canvas").read_text(encoding="utf-8"))
    check("architecture.canvas has nodes & edges", len(canvas.get("nodes", [])) >= 4 and len(canvas.get("edges", [])) >= 3)

    print(f"\nSummary: {passes} PASS | {fails} FAIL")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
