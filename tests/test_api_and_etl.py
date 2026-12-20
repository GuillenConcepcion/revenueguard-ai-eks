"""Pruebas unitarias e integración de ETL (IBM Telco Kaggle), calibración ECE y FastAPI/SHAP."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.main import (  # noqa: E402
    METRICS_PATH,
    CustomerFeatures,
    build_feature_row,
    recommend_action,
)
from backend.train import compute_ece  # noqa: E402
from etl.etl_pipeline import clean_telco_dataset  # noqa: E402


def test_etl_cleans_blank_total_charges_and_deduplicates():
    raw = pd.DataFrame(
        [
            {
                "customerID": "0001-A",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "One year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Bank transfer (automatic)",
                "MonthlyCharges": 55.5,
                "TotalCharges": " ",
                "Churn": "No",
            },
            {
                "customerID": "0001-A",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "One year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Bank transfer (automatic)",
                "MonthlyCharges": 55.5,
                "TotalCharges": " ",
                "Churn": "No",
            },
        ]
    )
    cleaned = clean_telco_dataset(raw)
    assert len(cleaned) == 1
    assert cleaned.loc[0, "total_charges"] == 55.5
    assert cleaned.loc[0, "autopay_enabled"] == 1
    assert cleaned.loc[0, "services_count"] == 3
    assert cleaned.loc[0, "churned"] == 0


def test_real_metrics_artifact_and_calibration():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert metrics["dataset"] == "IBM Telco Customer Churn (Kaggle)"
    assert metrics["dataset_rows"] == 7043
    assert len(metrics["model_comparison"]) == 3
    assert 0.0 <= metrics["metrics"]["ece"] <= 0.10
    assert len(metrics["feature_importance"]) >= 10

    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])
    ece, curve = compute_ece(y_true, y_prob, n_bins=5)
    assert 0.0 <= ece <= 0.2
    assert len(curve) > 0


def test_feature_row_and_recommendation():
    customer = CustomerFeatures(
        tenure_months=3,
        contract_type="Month-to-month",
        internet_service="Fiber optic",
        payment_method="Electronic check",
        monthly_charges=89.5,
        discount_pct=10.0,
        services_count=3,
    )
    row, net_mrr = build_feature_row(customer)
    assert net_mrr == round(89.5 * 0.9, 2)
    assert row.loc[0, "autopay_enabled"] == 0
    assert "Intervención inmediata" in recommend_action(0.75)
    assert "Retención preventiva" in recommend_action(0.45)
    assert "Bajo riesgo" in recommend_action(0.20)
