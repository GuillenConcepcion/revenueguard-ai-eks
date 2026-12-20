"""ETL reproducible sobre el dataset real IBM Telco Customer Churn (Kaggle).

Limpia valores nulos reales (11 filas con TotalCharges en blanco), normaliza
variables categóricas y carga los datos + vista SQL RFM en PostgreSQL.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

RAW_PATH = Path(os.getenv("RAW_DATA_PATH", Path(__file__).parent / "data" / "telco_churn_raw.csv"))
CLEAN_PATH = Path(os.getenv("DATA_PATH", Path(__file__).parent / "data" / "customers_clean.csv"))
SQL_VIEW_PATH = Path(__file__).parent / "sql" / "views.sql"

SERVICE_COLS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def clean_telco_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Limpia y transforma el dataset crudo IBM Telco Customer Churn."""
    df = raw_df.copy()

    # Limpieza real de TotalCharges (11 clientes nuevos con cadena vacía " ")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"].clip(lower=1))

    # Conteo real de servicios contratados (proxy de profundidad / Frequency)
    services_count = sum((df[col].astype(str).str.strip() == "Yes").astype(int) for col in SERVICE_COLS)

    cleaned = pd.DataFrame(
        {
            "customer_id": df["customerID"].astype(str).str.strip(),
            "senior_citizen": df["SeniorCitizen"].astype(int),
            "partner": (df["Partner"].astype(str).str.strip() == "Yes").astype(int),
            "dependents": (df["Dependents"].astype(str).str.strip() == "Yes").astype(int),
            "tenure_months": df["tenure"].astype(int),
            "contract_type": df["Contract"].astype(str).str.strip(),
            "internet_service": df["InternetService"].astype(str).str.strip(),
            "online_security": (df["OnlineSecurity"].astype(str).str.strip() == "Yes").astype(int),
            "tech_support": (df["TechSupport"].astype(str).str.strip() == "Yes").astype(int),
            "paperless_billing": (df["PaperlessBilling"].astype(str).str.strip() == "Yes").astype(int),
            "autopay_enabled": df["PaymentMethod"].astype(str).str.contains("automatic", case=False).astype(int),
            "payment_method": df["PaymentMethod"].astype(str).str.strip(),
            "services_count": services_count.astype(int),
            "monthly_charges": df["MonthlyCharges"].astype(float).round(2),
            "total_charges": df["TotalCharges"].astype(float).round(2),
            "churned": (df["Churn"].astype(str).str.strip() == "Yes").astype(int),
        }
    )

    cleaned = cleaned.drop_duplicates(subset=["customer_id"]).reset_index(drop=True)
    return cleaned


def load_to_postgres(df: pd.DataFrame, database_url: str) -> None:
    if database_url.startswith("postgresql://"):
        database_url = database_url.replace("postgresql://", "postgresql+psycopg2://", 1)
    engine = create_engine(database_url, pool_pre_ping=True)
    ddl_sql = SQL_VIEW_PATH.read_text(encoding="utf-8")

    with engine.begin() as conn:
        for stmt in ddl_sql.split(";"):
            cleaned_stmt = stmt.strip()
            if cleaned_stmt:
                conn.execute(text(cleaned_stmt))

        df.to_sql("customers", con=conn, if_exists="append", index=False, method="multi", chunksize=500)

        summary = conn.execute(
            text(
                "SELECT COUNT(*), ROUND(AVG(churned)::numeric, 4), ROUND(AVG(net_monthly_revenue)::numeric, 2) "
                "FROM customer_rfm_features"
            )
        ).fetchone()
        print(f"PostgreSQL loaded: rows={summary[0]}, churn_rate={summary[1]}, avg_mrr=${summary[2]}")


def main() -> None:
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found at {RAW_PATH}")

    raw_df = pd.read_csv(RAW_PATH)
    blank_count = int((raw_df["TotalCharges"].astype(str).str.strip() == "").sum())
    cleaned = clean_telco_dataset(raw_df)

    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(CLEAN_PATH, index=False)
    print(
        f"Cleaned IBM Telco dataset: {CLEAN_PATH} | rows={len(cleaned)} | "
        f"imputed_TotalCharges={blank_count} | churn_rate={cleaned['churned'].mean():.2%}"
    )

    database_url = os.getenv("DATABASE_URL")
    if database_url:
        load_to_postgres(cleaned, database_url)
    else:
        print("DATABASE_URL not set; skipping PostgreSQL load (CSV saved).")


if __name__ == "__main__":
    main()
