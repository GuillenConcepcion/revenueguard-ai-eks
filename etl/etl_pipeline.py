"""ETL reproducible para Churn Intelligence (Pandas -> PostgreSQL + vista RFM)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

SEED = 42
N_CUSTOMERS = 2500
DATA_PATH = Path(os.getenv("DATA_PATH", Path(__file__).parent / "data" / "customers_clean.csv"))
SQL_VIEW_PATH = Path(__file__).parent / "sql" / "views.sql"


def generate_customer_dataset(n: int = N_CUSTOMERS, seed: int = SEED) -> pd.DataFrame:
    """Genera un dataset sintético realista de clientes Telco/SaaS con comportamiento RFM."""
    rng = np.random.default_rng(seed)

    customer_ids = [f"CUST-{i:05d}" for i in range(1, n + 1)]
    tenure_months = rng.integers(1, 73, size=n)
    contract_type = rng.choice(
        ["Month-to-Month", "One Year", "Two Year"],
        size=n,
        p=[0.52, 0.25, 0.23],
    )
    internet_service = rng.choice(
        ["Fiber Optic", "DSL", "None"],
        size=n,
        p=[0.48, 0.34, 0.18],
    )
    autopay_enabled = rng.choice([True, False], size=n, p=[0.46, 0.54])

    base_charge = np.where(
        internet_service == "Fiber Optic",
        rng.normal(88, 16, size=n),
        np.where(internet_service == "DSL", rng.normal(58, 12, size=n), rng.normal(28, 7, size=n)),
    )
    monthly_charges = np.round(np.clip(base_charge, 18.0, 140.0), 2)
    discount_pct = np.round(
        np.clip(rng.choice([0, 5, 10, 15, 20, 25], size=n, p=[0.45, 0.15, 0.16, 0.12, 0.08, 0.04]), 0, 50),
        2,
    )
    effective_monthly = monthly_charges * (1.0 - discount_pct / 100.0)
    total_charges = np.round(np.clip(effective_monthly * tenure_months + rng.normal(0, 25, size=n), 18.0, 15000.0), 2)

    support_tickets_90d = rng.poisson(lam=np.where(contract_type == "Month-to-Month", 2.1, 1.0), size=n)
    recency_days = np.clip(rng.exponential(scale=np.where(autopay_enabled, 14, 29), size=n).astype(int), 1, 120)
    frequency_orders_12m = np.clip(rng.poisson(lam=np.where(tenure_months > 12, 11, 6), size=n), 1, 36)

    # Log-odds realista de churn (para que el simulador what-if refleje causalidad coherente)
    logit = (
        -1.35
        + 1.35 * (contract_type == "Month-to-Month")
        - 0.70 * (contract_type == "Two Year")
        + 0.45 * (internet_service == "Fiber Optic")
        + 0.018 * (monthly_charges - 60.0)
        - 0.048 * discount_pct
        - 0.032 * tenure_months
        + 0.36 * support_tickets_90d
        + 0.025 * (recency_days - 20.0)
        - 0.075 * (frequency_orders_12m - 8.0)
        - 0.55 * autopay_enabled.astype(float)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churned = rng.binomial(1, prob).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "tenure_months": tenure_months,
            "contract_type": contract_type,
            "internet_service": internet_service,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "discount_pct": discount_pct,
            "support_tickets_90d": support_tickets_90d,
            "recency_days": recency_days,
            "frequency_orders_12m": frequency_orders_12m,
            "autopay_enabled": autopay_enabled,
            "churned": churned,
        }
    )
    return df


def save_clean_csv(df: pd.DataFrame, path: Path = DATA_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved clean dataset: {path} ({len(df)} rows, churn_rate={df['churned'].mean():.2%})")
    return path


def load_to_postgres(df: pd.DataFrame, database_url: str) -> None:
    if database_url.startswith("postgresql://"):
        database_url = database_url.replace("postgresql://", "postgresql+psycopg2://", 1)
    engine = create_engine(database_url, pool_pre_ping=True)
    ddl_sql = SQL_VIEW_PATH.read_text(encoding="utf-8")

    with engine.begin() as conn:
        # Ejecutar DDL de tabla base + vista RFM
        for stmt in ddl_sql.split(";"):
            cleaned = stmt.strip()
            if cleaned:
                conn.execute(text(cleaned))

        # Carga idempotente (reemplaza solo si se ejecuta ETL)
        conn.execute(text("TRUNCATE TABLE customers"))
        df.to_sql("customers", con=conn, if_exists="append", index=False, method="multi", chunksize=500)

        summary = conn.execute(
            text(
                "SELECT COUNT(*), ROUND(AVG(churned)::numeric, 4), ROUND(AVG(net_monthly_revenue)::numeric, 2) "
                "FROM customer_rfm_features"
            )
        ).fetchone()
        print(f"PostgreSQL loaded: rows={summary[0]}, churn_rate={summary[1]}, avg_net_mrr=${summary[2]}")


def main() -> None:
    df = generate_customer_dataset()
    save_clean_csv(df)

    database_url = os.getenv("DATABASE_URL")
    if database_url:
        load_to_postgres(df, database_url)
    else:
        print("DATABASE_URL not set; skipping PostgreSQL load (CSV saved).")


if __name__ == "__main__":
    main()
