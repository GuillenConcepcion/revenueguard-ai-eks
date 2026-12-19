"""FastAPI REST Service para inferencia de Churn, métricas del modelo y KPIs RFM."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text

APP_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", APP_DIR / "artifacts" / "churn_model.joblib"))
METRICS_PATH = Path(os.getenv("METRICS_PATH", APP_DIR / "artifacts" / "model_metrics.json"))
DATABASE_URL = os.getenv("DATABASE_URL")
if DATABASE_URL and DATABASE_URL.startswith("postgresql://"):
    DATABASE_URL = DATABASE_URL.replace("postgresql://", "postgresql+psycopg2://", 1)

model_pipeline = None
model_metrics: dict = {}
db_engine = create_engine(DATABASE_URL, pool_pre_ping=True) if DATABASE_URL else None


class CustomerFeatures(BaseModel):
    tenure_months: int = Field(12, ge=0, le=120, description="Meses como cliente")
    contract_type: Literal["Month-to-Month", "One Year", "Two Year"] = "Month-to-Month"
    internet_service: Literal["Fiber Optic", "DSL", "None"] = "Fiber Optic"
    monthly_charges: float = Field(79.0, ge=0, le=500, description="Cargo mensual bruto (USD)")
    total_charges: float | None = Field(None, ge=0, description="Total histórico facturado (USD)")
    discount_pct: float = Field(0.0, ge=0, le=50, description="Descuento aplicado (%)")
    support_tickets_90d: int = Field(2, ge=0, le=50, description="Tickets de soporte últimos 90 días")
    recency_days: int = Field(25, ge=0, le=365, description="Días desde última interacción/compra")
    frequency_orders_12m: int = Field(6, ge=0, le=100, description="Frecuencia de transacciones últimos 12m")
    autopay_enabled: bool = False


class PredictionResponse(BaseModel):
    churn_probability: float
    risk_tier: Literal["Low", "Medium", "High"]
    model_name: str
    net_monthly_revenue: float
    estimated_annual_revenue_at_risk: float
    recommended_action: str
    key_risk_drivers: list[str]


def compute_recommendation(prob: float, data: CustomerFeatures) -> tuple[str, list[str]]:
    drivers: list[str] = []
    if data.contract_type == "Month-to-Month":
        drivers.append("Contrato mensual sin permanencia")
    if data.support_tickets_90d >= 3:
        drivers.append(f"Alta fricción de soporte ({data.support_tickets_90d} tickets/90d)")
    if data.recency_days >= 30:
        drivers.append(f"Inactividad reciente ({data.recency_days} días)")
    if data.frequency_orders_12m <= 5:
        drivers.append(f"Baja frecuencia anual ({data.frequency_orders_12m} órdenes)")
    if not data.autopay_enabled:
        drivers.append("Pago automático desactivado")
    if data.discount_pct == 0 and data.monthly_charges >= 75:
        drivers.append("Cargo mensual alto sin descuento")

    if prob >= 0.65:
        action = "Intervención inmediata: ofrecer plan anual con 15% de descuento y contacto proactivo de soporte."
    elif prob >= 0.35:
        action = "Retención preventiva: incentivar autopay + descuento de 5-10% y seguimiento de satisfacción."
    else:
        action = "Bajo riesgo: mantener experiencia actual y explorar upselling anual."

    return action, drivers[:4]


@asynccontextmanager
async def lifespan(_: FastAPI):
    global model_pipeline, model_metrics
    if MODEL_PATH.exists():
        model_pipeline = joblib.load(MODEL_PATH)
    if METRICS_PATH.exists():
        model_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    yield


app = FastAPI(
    title="Churn Intelligence API",
    description="Servicio REST de inferencia ML (XGBoost / Baseline) y analítica RFM para retención de clientes.",
    version="1.0.0",
    lifespan=lifespan,
)

allowed_origins = os.getenv("ALLOWED_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["Operations"])
def health() -> dict:
    return {"status": "ok"}


@app.get("/ready", tags=["Operations"])
def ready() -> dict:
    model_ok = model_pipeline is not None
    db_ok = True
    if db_engine is not None:
        try:
            with db_engine.connect() as conn:
                conn.execute(text("SELECT 1"))
        except Exception:
            db_ok = False

    if not model_ok or not db_ok:
        raise HTTPException(
            status_code=503,
            detail={"status": "not_ready", "model_loaded": model_ok, "database_connected": db_ok},
        )
    return {"status": "ready", "model_loaded": model_ok, "database_connected": db_ok}


@app.post("/predict", response_model=PredictionResponse, tags=["Machine Learning"])
def predict(customer: CustomerFeatures) -> PredictionResponse:
    if model_pipeline is None:
        raise HTTPException(status_code=503, detail="Modelo no cargado. Ejecuta train.py primero.")

    net_monthly = round(customer.monthly_charges * (1.0 - customer.discount_pct / 100.0), 2)
    total_charges = (
        customer.total_charges
        if customer.total_charges is not None
        else round(net_monthly * max(customer.tenure_months, 1), 2)
    )

    row = pd.DataFrame(
        [
            {
                "tenure_months": customer.tenure_months,
                "contract_type": customer.contract_type,
                "internet_service": customer.internet_service,
                "monthly_charges": customer.monthly_charges,
                "total_charges": total_charges,
                "discount_pct": customer.discount_pct,
                "support_tickets_90d": customer.support_tickets_90d,
                "recency_days": customer.recency_days,
                "frequency_orders_12m": customer.frequency_orders_12m,
                "autopay_enabled": int(customer.autopay_enabled),
            }
        ]
    )

    prob = float(model_pipeline.predict_proba(row)[0, 1])
    tier: Literal["Low", "Medium", "High"] = (
        "High" if prob >= 0.65 else "Medium" if prob >= 0.35 else "Low"
    )
    action, drivers = compute_recommendation(prob, customer)

    return PredictionResponse(
        churn_probability=round(prob, 4),
        risk_tier=tier,
        model_name=model_metrics.get("selected_model", "unknown"),
        net_monthly_revenue=net_monthly,
        estimated_annual_revenue_at_risk=round(net_monthly * 12 * prob, 2),
        recommended_action=action,
        key_risk_drivers=drivers,
    )


@app.get("/metrics", tags=["Machine Learning"])
def get_metrics() -> dict:
    if not model_metrics:
        raise HTTPException(status_code=404, detail="Métricas del modelo no disponibles.")
    return model_metrics


@app.get("/customers/summary", tags=["Analytics"])
def get_customers_summary() -> dict:
    if db_engine is None:
        raise HTTPException(status_code=503, detail="DATABASE_URL no configurada.")
    try:
        with db_engine.connect() as conn:
            overall = conn.execute(
                text(
                    """
                    SELECT
                        COUNT(*) AS total_customers,
                        ROUND((AVG(churned) * 100)::numeric, 2) AS churn_rate_pct,
                        ROUND(AVG(net_monthly_revenue)::numeric, 2) AS avg_net_mrr,
                        ROUND(SUM(net_monthly_revenue)::numeric, 2) AS total_mrr,
                        ROUND(AVG(recency_days)::numeric, 1) AS avg_recency_days,
                        ROUND(AVG(frequency_orders_12m)::numeric, 1) AS avg_frequency_12m
                    FROM customer_rfm_features
                    """
                )
            ).mappings().one()

            by_contract = conn.execute(
                text(
                    """
                    SELECT
                        contract_type,
                        COUNT(*) AS customers,
                        ROUND((AVG(churned) * 100)::numeric, 2) AS churn_rate_pct,
                        ROUND(AVG(net_monthly_revenue)::numeric, 2) AS avg_mrr
                    FROM customer_rfm_features
                    GROUP BY contract_type
                    ORDER BY churn_rate_pct DESC
                    """
                )
            ).mappings().all()

            by_cohort = conn.execute(
                text(
                    """
                    SELECT
                        tenure_cohort,
                        COUNT(*) AS customers,
                        ROUND((AVG(churned) * 100)::numeric, 2) AS churn_rate_pct,
                        ROUND(AVG(m_score)::numeric, 2) AS avg_monetary_score
                    FROM customer_rfm_features
                    GROUP BY tenure_cohort
                    ORDER BY tenure_cohort
                    """
                )
            ).mappings().all()

        return {
            "overall": {k: float(v) if v is not None else 0 for k, v in overall.items()},
            "by_contract": [dict(r) for r in by_contract],
            "by_cohort": [dict(r) for r in by_cohort],
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Error consultando vista RFM: {exc}") from exc
