"""FastAPI REST Service para Churn (IBM Telco Kaggle), SHAP local y simulación Monte Carlo."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import uuid
from collections import Counter, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
from sklearn.linear_model import LogisticRegression
from sqlalchemy import create_engine, text

APP_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", APP_DIR / "artifacts" / "churn_model.joblib"))
BACKGROUND_PATH = Path(os.getenv("BACKGROUND_PATH", APP_DIR / "artifacts" / "shap_background.joblib"))
METRICS_PATH = Path(os.getenv("METRICS_PATH", APP_DIR / "artifacts" / "model_metrics.json"))
DRIFT_STATUS_PATH = Path(os.getenv("DRIFT_STATUS_PATH", APP_DIR / "artifacts" / "drift_status.json"))

logger = logging.getLogger("revenueguard.api")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def log_json(event: str, **fields) -> None:
    payload = {"timestamp": datetime.now(timezone.utc).isoformat(), "level": "INFO", "event": event, **fields}
    logger.info(json.dumps(payload, ensure_ascii=False))
DATABASE_URL = os.getenv("DATABASE_URL")
if DATABASE_URL and DATABASE_URL.startswith("postgresql://"):
    DATABASE_URL = DATABASE_URL.replace("postgresql://", "postgresql+psycopg2://", 1)

FEATURE_COLS = [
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

model_pipeline = None
shap_explainer = None
model_metrics: dict = {}
model_sha256_actual: str | None = None
db_engine = create_engine(DATABASE_URL, pool_pre_ping=True) if DATABASE_URL else None

# Métricas ligeras en memoria para Prometheus exposition (/prometheus/metrics)
REQUEST_COUNTER: Counter[tuple[str, str, int]] = Counter()
PREDICTION_RISK_COUNTER: Counter[str] = Counter()
INFERENCE_LATENCY_SUM: float = 0.0
INFERENCE_LATENCY_COUNT: int = 0
INFERENCE_LATENCIES_MS: deque[float] = deque(maxlen=1000)


def _load_latest_psi() -> float:
    if DRIFT_STATUS_PATH.exists():
        try:
            data = json.loads(DRIFT_STATUS_PATH.read_text(encoding="utf-8"))
            return float(data.get("max_psi", 0.0))
        except Exception:
            return 0.0
    return 0.0


def _compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class CustomerFeatures(BaseModel):
    senior_citizen: bool = False
    partner: bool = False
    dependents: bool = False
    tenure_months: int = Field(6, ge=0, le=120, description="Meses como cliente")
    contract_type: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    internet_service: Literal["Fiber optic", "DSL", "No"] = "Fiber optic"
    payment_method: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = "Electronic check"
    online_security: bool = False
    tech_support: bool = False
    paperless_billing: bool = True
    autopay_enabled: bool = False
    services_count: int = Field(3, ge=0, le=8, description="Servicios contratados (0-8)")
    monthly_charges: float = Field(85.0, ge=0, le=300, description="Cargo mensual bruto (USD)")
    total_charges: float | None = Field(None, ge=0, description="Total histórico facturado (USD)")
    discount_pct: float = Field(0.0, ge=0, le=40, description="Descuento simulado aplicado (%)")


class ShapContribution(BaseModel):
    feature: str
    shap_value: float
    direction: Literal["aumenta_riesgo", "reduce_riesgo"]


class PredictionResponse(BaseModel):
    churn_probability: float
    risk_tier: Literal["Low", "Medium", "High"]
    model_name: str
    net_monthly_revenue: float
    estimated_annual_revenue_at_risk: float
    recommended_action: str
    shap_contributions: list[ShapContribution]


def build_feature_row(data: CustomerFeatures) -> tuple[pd.DataFrame, float]:
    net_monthly = round(data.monthly_charges * (1.0 - data.discount_pct / 100.0), 2)
    total_charges = (
        data.total_charges
        if data.total_charges is not None
        else round(net_monthly * max(data.tenure_months, 1), 2)
    )
    autopay = int(data.autopay_enabled or "automatic" in data.payment_method.lower())
    row = pd.DataFrame(
        [
            {
                "senior_citizen": int(data.senior_citizen),
                "partner": int(data.partner),
                "dependents": int(data.dependents),
                "tenure_months": data.tenure_months,
                "online_security": int(data.online_security),
                "tech_support": int(data.tech_support),
                "paperless_billing": int(data.paperless_billing),
                "autopay_enabled": autopay,
                "services_count": data.services_count,
                "monthly_charges": net_monthly,
                "total_charges": total_charges,
                "contract_type": data.contract_type,
                "internet_service": data.internet_service,
                "payment_method": data.payment_method,
            }
        ]
    )
    return row, net_monthly


def compute_local_shap(row: pd.DataFrame, top_k: int = 8) -> list[ShapContribution]:
    if model_pipeline is None or shap_explainer is None:
        return []
    pre = model_pipeline.named_steps["preprocessor"]
    X_t = pre.transform(row)
    names = [n.replace("num__", "").replace("cat__", "") for n in pre.get_feature_names_out()]

    raw_vals = shap_explainer.shap_values(X_t)
    if isinstance(raw_vals, list):
        vals = raw_vals[1][0]
    elif raw_vals.ndim == 3:
        vals = raw_vals[0, :, 1]
    else:
        vals = raw_vals[0]

    ranked = sorted(zip(names, vals), key=lambda pair: abs(pair[1]), reverse=True)[:top_k]
    return [
        ShapContribution(
            feature=name,
            shap_value=round(float(val), 4),
            direction="aumenta_riesgo" if val >= 0 else "reduce_riesgo",
        )
        for name, val in ranked
    ]


def recommend_action(prob: float) -> str:
    if prob >= 0.65:
        return "Intervención inmediata: migrar a contrato 1 año + 15% descuento + TechSupport / Autopay."
    if prob >= 0.35:
        return "Retención preventiva: incentivar Autopay + OnlineSecurity / descuento 5-10%."
    return "Bajo riesgo: no subsidiar con descuento; preservar margen y evaluar upselling."


def _init_explainer() -> None:
    global shap_explainer
    if model_pipeline is None:
        shap_explainer = None
        return
    model = model_pipeline.named_steps["model"]
    if isinstance(model, LogisticRegression) and BACKGROUND_PATH.exists():
        bg = joblib.load(BACKGROUND_PATH)
        shap_explainer = shap.LinearExplainer(model, bg)
    elif not isinstance(model, LogisticRegression):
        shap_explainer = shap.TreeExplainer(model)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global model_pipeline, model_metrics, model_sha256_actual
    if MODEL_PATH.exists():
        model_sha256_actual = _compute_sha256(MODEL_PATH)
        model_pipeline = joblib.load(MODEL_PATH)
        _init_explainer()
    if METRICS_PATH.exists():
        model_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    yield


app = FastAPI(
    title="RevenueGuard AI — Churn & Monte Carlo API",
    description="Inferencia ML sobre IBM Telco Customer Churn (Kaggle), explicabilidad local SHAP y simulación Monte Carlo.",
    version="2.0.0",
    lifespan=lifespan,
)

# CORS seguro: nunca permitir allow_credentials=True junto con wildcard "*"
raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501")
allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]
allow_creds = "*" not in allowed_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=allow_creds,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_id_and_metrics_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    response.headers["X-Request-ID"] = request_id
    REQUEST_COUNTER[(request.method, request.url.path, response.status_code)] += 1
    if request.url.path != "/prometheus/metrics":
        log_json(
            "http_request",
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            latency_ms=elapsed_ms,
            model=model_metrics.get("selected_model", "unloaded"),
        )
    return response


@app.get("/health", tags=["Operations"])
def health() -> dict:
    return {"status": "ok"}


@app.get("/ready", tags=["Operations"])
def ready() -> dict:
    model_ok = model_pipeline is not None
    expected_sha = model_metrics.get("model_sha256")
    integrity_ok = bool(model_ok and (not expected_sha or model_sha256_actual == expected_sha))
    db_ok = True
    if db_engine is not None:
        try:
            with db_engine.connect() as conn:
                conn.execute(text("SELECT 1"))
        except Exception:
            db_ok = False
    if not model_ok or not integrity_ok or not db_ok:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "not_ready",
                "model_loaded": model_ok,
                "sha256_verified": integrity_ok,
                "database_connected": db_ok,
            },
        )
    return {
        "status": "ready",
        "model_loaded": model_ok,
        "sha256_verified": integrity_ok,
        "model_sha256_prefix": model_sha256_actual[:12] if model_sha256_actual else None,
        "database_connected": db_ok,
        "shap_ready": shap_explainer is not None,
    }


@app.get("/prometheus/metrics", response_class=PlainTextResponse, tags=["Operations"])
def prometheus_metrics() -> str:
    lines = [
        "# HELP revenueguard_model_ready Whether the ML model is loaded and SHA-256 verified.",
        "# TYPE revenueguard_model_ready gauge",
        f"revenueguard_model_ready {1 if model_pipeline is not None else 0}",
        "# HELP revenueguard_http_requests_total Total HTTP requests handled by FastAPI.",
        "# TYPE revenueguard_http_requests_total counter",
    ]
    for (method, path, status), cnt in sorted(REQUEST_COUNTER.items()):
        lines.append(f'revenueguard_http_requests_total{{method="{method}",path="{path}",status="{status}"}} {cnt}')
    lines.append("# HELP revenueguard_predictions_total Total churn predictions grouped by risk tier.")
    lines.append("# TYPE revenueguard_predictions_total counter")
    for tier in ("Low", "Medium", "High"):
        lines.append(f'revenueguard_predictions_total{{risk_tier="{tier}"}} {PREDICTION_RISK_COUNTER.get(tier, 0)}')
    avg_ms = (INFERENCE_LATENCY_SUM / INFERENCE_LATENCY_COUNT * 1000.0) if INFERENCE_LATENCY_COUNT else 0.0
    p95_ms = float(np.percentile(list(INFERENCE_LATENCIES_MS), 95)) if INFERENCE_LATENCIES_MS else 0.0
    latest_psi = _load_latest_psi()
    lines.append("# HELP revenueguard_inference_latency_ms_avg Average /predict latency in milliseconds.")
    lines.append("# TYPE revenueguard_inference_latency_ms_avg gauge")
    lines.append(f"revenueguard_inference_latency_ms_avg {avg_ms:.3f}")
    lines.append("# HELP revenueguard_inference_latency_ms_p95 Rolling P95 /predict latency in milliseconds.")
    lines.append("# TYPE revenueguard_inference_latency_ms_p95 gauge")
    lines.append(f"revenueguard_inference_latency_ms_p95 {p95_ms:.3f}")
    lines.append("# HELP revenueguard_data_drift_psi_max Latest maximum PSI drift score across monitored features.")
    lines.append("# TYPE revenueguard_data_drift_psi_max gauge")
    lines.append(f"revenueguard_data_drift_psi_max {latest_psi:.4f}")
    return "\n".join(lines) + "\n"


@app.post("/predict", response_model=PredictionResponse, tags=["Machine Learning"])
def predict(customer: CustomerFeatures) -> PredictionResponse:
    global INFERENCE_LATENCY_SUM, INFERENCE_LATENCY_COUNT
    if model_pipeline is None:
        raise HTTPException(status_code=503, detail="Modelo no cargado. Ejecuta train.py primero.")

    t0 = time.perf_counter()
    row, net_monthly = build_feature_row(customer)
    prob = float(model_pipeline.predict_proba(row)[0, 1])
    tier: Literal["Low", "Medium", "High"] = (
        "High" if prob >= 0.65 else "Medium" if prob >= 0.35 else "Low"
    )
    shap_contribs = compute_local_shap(row, top_k=8)
    latency_s = time.perf_counter() - t0
    INFERENCE_LATENCY_SUM += latency_s
    INFERENCE_LATENCY_COUNT += 1
    INFERENCE_LATENCIES_MS.append(latency_s * 1000.0)
    PREDICTION_RISK_COUNTER[tier] += 1

    return PredictionResponse(
        churn_probability=round(prob, 4),
        risk_tier=tier,
        model_name=model_metrics.get("selected_model", "unknown"),
        net_monthly_revenue=net_monthly,
        estimated_annual_revenue_at_risk=round(net_monthly * 12 * prob, 2),
        recommended_action=recommend_action(prob),
        shap_contributions=shap_contribs,
    )


class SimulationRequest(BaseModel):
    risk_threshold: float = Field(0.45, ge=0.10, le=0.95)
    discount_pct: float = Field(15.0, ge=0.0, le=40.0)
    offer_acceptance_rate: float = Field(0.55, ge=0.05, le=0.99)
    contact_cost_usd: float = Field(15.0, ge=0.0, le=200.0)
    upgrade_to_one_year: bool = True
    enable_autopay: bool = True
    add_tech_support: bool = False
    n_simulations: int = Field(2000, ge=200, le=10000)
    horizon_months: int = Field(12, ge=3, le=36)
    seed: int = 42


@app.post("/simulate", tags=["Simulation"])
def simulate_retention(req: SimulationRequest) -> dict:
    """Simulación probabilística Monte Carlo (Beta-Bernoulli) sobre la cartera real IBM Telco."""
    if model_pipeline is None:
        raise HTTPException(status_code=503, detail="Modelo no cargado. Ejecuta train.py primero.")
    if db_engine is None:
        raise HTTPException(status_code=503, detail="DATABASE_URL no configurada.")

    try:
        with db_engine.connect() as conn:
            df = pd.read_sql("SELECT * FROM customer_rfm_features", con=conn)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Error leyendo cartera RFM: {exc}") from exc

    if df.empty:
        raise HTTPException(status_code=404, detail="No hay clientes en customer_rfm_features.")

    base_X = df[FEATURE_COLS].copy()
    p_base = model_pipeline.predict_proba(base_X)[:, 1]
    mrr_base = df["net_monthly_revenue"].astype(float).to_numpy()

    sim_X = base_X.copy()
    mrr_accept = mrr_base * (1.0 - req.discount_pct / 100.0)
    sim_X["monthly_charges"] = mrr_accept
    if req.upgrade_to_one_year:
        sim_X.loc[sim_X["contract_type"] == "Month-to-month", "contract_type"] = "One year"
    if req.enable_autopay:
        sim_X["autopay_enabled"] = 1
        sim_X.loc[sim_X["payment_method"].isin(["Electronic check", "Mailed check"]), "payment_method"] = (
            "Bank transfer (automatic)"
        )
    if req.add_tech_support:
        sim_X["tech_support"] = 1

    p_accept = model_pipeline.predict_proba(sim_X)[:, 1]
    targeted = p_base >= req.risk_threshold
    n_targeted = int(targeted.sum())

    if n_targeted == 0:
        base_var = round(float((p_base * mrr_base * req.horizon_months).sum()), 2)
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
                "base_revenue_at_risk_usd": base_var,
                "strategy_revenue_at_risk_usd": base_var,
            },
            "histogram": {"bin_centers": [], "counts": []},
            "threshold_curve": [],
            "optimal_threshold": req.risk_threshold,
        }

    rng = np.random.default_rng(req.seed)
    horizon = float(req.horizon_months)
    p_b_t, p_a_t = p_base[targeted], p_accept[targeted]
    mrr_b_t, mrr_a_t = mrr_base[targeted], mrr_accept[targeted]

    conc = 20.0
    accept_rates = rng.beta(max(req.offer_acceptance_rate * conc, 0.5), max((1.0 - req.offer_acceptance_rate) * conc, 0.5), size=req.n_simulations)
    p_eff = p_b_t[None, :] * (1.0 - accept_rates[:, None]) + p_a_t[None, :] * accept_rates[:, None]
    mrr_eff = mrr_b_t[None, :] * (1.0 - accept_rates[:, None]) + mrr_a_t[None, :] * accept_rates[:, None]

    campaign_cost = n_targeted * req.contact_cost_usd
    base_rev_mean = float(((1.0 - p_b_t) * mrr_b_t * horizon).sum())
    rev_base_std = float(np.sqrt((p_b_t * (1.0 - p_b_t) * (mrr_b_t * horizon) ** 2).sum()))
    rev_eff_mean = ((1.0 - p_eff) * mrr_eff * horizon).sum(axis=1)
    rev_eff_std = np.sqrt((p_eff * (1.0 - p_eff) * (mrr_eff * horizon) ** 2).sum(axis=1))

    net_benefit_sim = (rng.normal(rev_eff_mean, rev_eff_std) - rng.normal(base_rev_mean, rev_base_std, size=req.n_simulations)) - campaign_cost
    saved_customers_sim = rng.normal(float(p_b_t.sum()), float(np.sqrt((p_b_t * (1.0 - p_b_t)).sum())), size=req.n_simulations) - rng.normal(
        p_eff.sum(axis=1), np.sqrt((p_eff * (1.0 - p_eff)).sum(axis=1))
    )

    counts, bin_edges = np.histogram(net_benefit_sim, bins=30)
    bin_centers = ((bin_edges[:-1] + bin_edges[1:]) / 2.0).round(2).tolist()

    thresholds = np.round(np.arange(0.20, 0.90, 0.05), 2)
    threshold_curve = []
    for tau in thresholds:
        mask = p_base >= tau
        cnt = int(mask.sum())
        if cnt == 0:
            exp_net = 0.0
        else:
            p_eff_d = p_base[mask] * (1.0 - req.offer_acceptance_rate) + p_accept[mask] * req.offer_acceptance_rate
            mrr_eff_d = mrr_base[mask] * (1.0 - req.offer_acceptance_rate) + mrr_accept[mask] * req.offer_acceptance_rate
            gain = ((1.0 - p_eff_d) * mrr_eff_d - (1.0 - p_base[mask]) * mrr_base[mask]) * horizon
            exp_net = float(gain.sum() - cnt * req.contact_cost_usd)
        threshold_curve.append({"threshold": float(tau), "targeted_customers": cnt, "expected_net_benefit_usd": round(exp_net, 2)})

    optimal_entry = max(threshold_curve, key=lambda x: x["expected_net_benefit_usd"])
    base_var_total = float((p_base * mrr_base * horizon).sum())
    p_eff_vec, mrr_eff_vec = p_base.copy(), mrr_base.copy()
    p_eff_vec[targeted] = p_base[targeted] * (1.0 - req.offer_acceptance_rate) + p_accept[targeted] * req.offer_acceptance_rate
    mrr_eff_vec[targeted] = mrr_base[targeted] * (1.0 - req.offer_acceptance_rate) + mrr_accept[targeted] * req.offer_acceptance_rate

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
            "strategy_revenue_at_risk_usd": round(float((p_eff_vec * mrr_eff_vec * horizon).sum()), 2),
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
                        ROUND(AVG(tenure_months)::numeric, 1) AS avg_tenure_months,
                        ROUND(AVG(services_count)::numeric, 1) AS avg_services_count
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
                        ROUND(AVG(m_monetary_score)::numeric, 2) AS avg_monetary_score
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
