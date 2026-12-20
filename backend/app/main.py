"""FastAPI REST Service para inferencia de Churn, métricas del modelo y KPIs RFM."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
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


class SimulationRequest(BaseModel):
    risk_threshold: float = Field(0.50, ge=0.10, le=0.95, description="Umbral mínimo P(churn) para intervenir")
    discount_pct: float = Field(15.0, ge=0.0, le=40.0, description="Descuento ofrecido en la campaña (%)")
    offer_acceptance_rate: float = Field(0.55, ge=0.05, le=0.99, description="Tasa media esperada de aceptación")
    contact_cost_usd: float = Field(15.0, ge=0.0, le=200.0, description="Costo operativo por cliente contactado (USD)")
    upgrade_to_one_year: bool = Field(True, description="Si el cliente acepta, migra Month-to-Month -> One Year")
    enable_autopay: bool = Field(True, description="Si el cliente acepta, activa pago automático")
    n_simulations: int = Field(2000, ge=200, le=10000, description="Número de iteraciones Monte Carlo")
    horizon_months: int = Field(12, ge=3, le=36, description="Horizonte financiero en meses")
    seed: int = Field(42, description="Semilla aleatoria reproducible")


@app.post("/simulate", tags=["Simulation"])
def simulate_retention(req: SimulationRequest) -> dict:
    """Simulación probabilística Monte Carlo de campañas de retención sobre la cartera RFM."""
    if model_pipeline is None:
        raise HTTPException(status_code=503, detail="Modelo no cargado. Ejecuta train.py primero.")
    if db_engine is None:
        raise HTTPException(status_code=503, detail="DATABASE_URL no configurada.")

    feature_cols = [
        "tenure_months",
        "contract_type",
        "internet_service",
        "monthly_charges",
        "total_charges",
        "discount_pct",
        "support_tickets_90d",
        "recency_days",
        "frequency_orders_12m",
        "autopay_enabled",
    ]
    try:
        with db_engine.connect() as conn:
            df = pd.read_sql("SELECT * FROM customer_rfm_features", con=conn)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Error leyendo cartera RFM: {exc}") from exc

    if df.empty:
        raise HTTPException(status_code=404, detail="No hay clientes en customer_rfm_features.")

    df["autopay_enabled"] = df["autopay_enabled"].astype(int)
    base_X = df[feature_cols].copy()
    p_base = model_pipeline.predict_proba(base_X)[:, 1]
    mrr_base = df["net_monthly_revenue"].astype(float).to_numpy()

    # Construir escenario contrafactual si el cliente acepta la oferta
    sim_X = base_X.copy()
    sim_X["discount_pct"] = np.clip(sim_X["discount_pct"].astype(float) + req.discount_pct, 0.0, 50.0)
    if req.upgrade_to_one_year:
        sim_X.loc[sim_X["contract_type"] == "Month-to-Month", "contract_type"] = "One Year"
    if req.enable_autopay:
        sim_X["autopay_enabled"] = 1

    p_accept = model_pipeline.predict_proba(sim_X)[:, 1]
    mrr_accept = (
        df["monthly_charges"].astype(float).to_numpy() * (1.0 - sim_X["discount_pct"].astype(float).to_numpy() / 100.0)
    )

    # Identificar clientes objetivo
    targeted = p_base >= req.risk_threshold
    n_targeted = int(targeted.sum())

    if n_targeted == 0:
        return {
            "summary": {
                "total_customers": int(len(df)),
                "targeted_customers": 0,
                "targeted_pct": 0.0,
                "expected_net_benefit_usd": 0.0,
                "median_net_benefit_usd": 0.0,
                "p5_net_benefit_usd": 0.0,
                "p95_net_benefit_usd": 0.0,
                "prob_positive_roi": 0.0,
                "expected_customers_saved": 0.0,
                "total_campaign_cost_usd": 0.0,
                "base_revenue_at_risk_usd": round(float((p_base * mrr_base * req.horizon_months).sum()), 2),
                "strategy_revenue_at_risk_usd": round(float((p_base * mrr_base * req.horizon_months).sum()), 2),
            },
            "histogram": {"bin_centers": [], "counts": []},
            "threshold_curve": [],
            "optimal_threshold": req.risk_threshold,
        }

    # Simulación Monte Carlo vectorizada (incertidumbre en aceptación Beta + churn Bernoulli)
    rng = np.random.default_rng(req.seed)
    horizon = float(req.horizon_months)

    p_b_t = p_base[targeted]
    p_a_t = p_accept[targeted]
    mrr_b_t = mrr_base[targeted]
    mrr_a_t = mrr_accept[targeted]

    # Parámetros Beta centrados en offer_acceptance_rate (dispersión moderada ~ concentración 20)
    conc = 20.0
    alpha = max(req.offer_acceptance_rate * conc, 0.5)
    beta = max((1.0 - req.offer_acceptance_rate) * conc, 0.5)
    accept_rates = rng.beta(alpha, beta, size=req.n_simulations)

    # Ingreso retenido esperado por cliente y simulación con varianza binomial
    p_effective = p_b_t[None, :] * (1.0 - accept_rates[:, None]) + p_a_t[None, :] * accept_rates[:, None]
    mrr_effective = mrr_b_t[None, :] * (1.0 - accept_rates[:, None]) + mrr_a_t[None, :] * accept_rates[:, None]

    # Varianza del churn agregado vía aproximación normal de suma de Bernoulli (rápida y precisa para N>=30)
    # y muestreo directo cuando n_targeted es pequeño
    campaign_cost = n_targeted * req.contact_cost_usd
    base_rev_mean = float(((1.0 - p_b_t) * mrr_b_t * horizon).sum())

    if n_targeted <= 400:
        churn_base_draws = rng.binomial(1, np.broadcast_to(p_b_t, (req.n_simulations, n_targeted)))
        churn_eff_draws = rng.binomial(1, p_effective)
        rev_base_sim = ((1 - churn_base_draws) * mrr_b_t[None, :] * horizon).sum(axis=1)
        rev_eff_sim = ((1 - churn_eff_draws) * mrr_effective * horizon).sum(axis=1)
        saved_customers_sim = (churn_base_draws.sum(axis=1) - churn_eff_draws.sum(axis=1)).astype(float)
    else:
        rev_eff_mean = ((1.0 - p_effective) * mrr_effective * horizon).sum(axis=1)
        rev_eff_std = np.sqrt((p_effective * (1.0 - p_effective) * (mrr_effective * horizon) ** 2).sum(axis=1))
        rev_base_std = float(np.sqrt((p_b_t * (1.0 - p_b_t) * (mrr_b_t * horizon) ** 2).sum()))
        rev_base_sim = rng.normal(base_rev_mean, rev_base_std, size=req.n_simulations)
        rev_eff_sim = rng.normal(rev_eff_mean, rev_eff_std)

        base_churn_mean = float(p_b_t.sum())
        base_churn_std = float(np.sqrt((p_b_t * (1.0 - p_b_t)).sum()))
        eff_churn_mean = p_effective.sum(axis=1)
        eff_churn_std = np.sqrt((p_effective * (1.0 - p_effective)).sum(axis=1))
        saved_customers_sim = rng.normal(base_churn_mean, base_churn_std, size=req.n_simulations) - rng.normal(
            eff_churn_mean, eff_churn_std
        )

    net_benefit_sim = (rev_eff_sim - rev_base_sim) - campaign_cost

    # Histograma compacto (30 bins)
    counts, bin_edges = np.histogram(net_benefit_sim, bins=30)
    bin_centers = ((bin_edges[:-1] + bin_edges[1:]) / 2.0).round(2).tolist()

    # Curva determinística de optimización de umbral tau (0.20 a 0.85)
    thresholds = np.round(np.arange(0.20, 0.90, 0.05), 2)
    threshold_curve = []
    for tau in thresholds:
        mask = p_base >= tau
        cnt = int(mask.sum())
        if cnt == 0:
            exp_net = 0.0
        else:
            p_eff_det = p_base[mask] * (1.0 - req.offer_acceptance_rate) + p_accept[mask] * req.offer_acceptance_rate
            mrr_eff_det = mrr_base[mask] * (1.0 - req.offer_acceptance_rate) + mrr_accept[mask] * req.offer_acceptance_rate
            gain = ((1.0 - p_eff_det) * mrr_eff_det - (1.0 - p_base[mask]) * mrr_base[mask]) * horizon
            exp_net = float(gain.sum() - cnt * req.contact_cost_usd)
        threshold_curve.append(
            {"threshold": float(tau), "targeted_customers": cnt, "expected_net_benefit_usd": round(exp_net, 2)}
        )

    optimal_entry = max(threshold_curve, key=lambda x: x["expected_net_benefit_usd"])

    base_var_total = float((p_base * mrr_base * horizon).sum())
    p_eff_mean_vec = p_base.copy()
    mrr_eff_mean_vec = mrr_base.copy()
    p_eff_mean_vec[targeted] = (
        p_base[targeted] * (1.0 - req.offer_acceptance_rate) + p_accept[targeted] * req.offer_acceptance_rate
    )
    mrr_eff_mean_vec[targeted] = (
        mrr_base[targeted] * (1.0 - req.offer_acceptance_rate) + mrr_accept[targeted] * req.offer_acceptance_rate
    )
    strategy_var_total = float((p_eff_mean_vec * mrr_eff_mean_vec * horizon).sum())

    return {
        "summary": {
            "total_customers": int(len(df)),
            "targeted_customers": n_targeted,
            "targeted_pct": round(100.0 * n_targeted / len(df), 2),
            "expected_net_benefit_usd": round(float(net_benefit_sim.mean()), 2),
            "median_net_benefit_usd": round(float(np.median(net_benefit_sim)), 2),
            "p5_net_benefit_usd": round(float(np.percentile(net_benefit_sim, 5)), 2),
            "p95_net_benefit_usd": round(float(np.percentile(net_benefit_sim, 95)), 2),
            "prob_positive_roi": round(float((net_benefit_sim > 0).mean() * 100.0), 2),
            "expected_customers_saved": round(float(saved_customers_sim.mean()), 1),
            "total_campaign_cost_usd": round(float(campaign_cost), 2),
            "base_revenue_at_risk_usd": round(base_var_total, 2),
            "strategy_revenue_at_risk_usd": round(strategy_var_total, 2),
        },
        "histogram": {"bin_centers": bin_centers, "counts": counts.tolist()},
        "threshold_curve": threshold_curve,
        "optimal_threshold": optimal_entry["threshold"],
    }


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
