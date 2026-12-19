-- Vista analítica RFM (Recency, Frequency, Monetary) y segmentación para ML
CREATE TABLE IF NOT EXISTS customers (
    customer_id VARCHAR(32) PRIMARY KEY,
    tenure_months INT NOT NULL CHECK (tenure_months >= 0),
    contract_type VARCHAR(32) NOT NULL,
    internet_service VARCHAR(32) NOT NULL,
    monthly_charges NUMERIC(10, 2) NOT NULL CHECK (monthly_charges >= 0),
    total_charges NUMERIC(12, 2) NOT NULL CHECK (total_charges >= 0),
    discount_pct NUMERIC(5, 2) NOT NULL DEFAULT 0 CHECK (discount_pct >= 0 AND discount_pct <= 50),
    support_tickets_90d INT NOT NULL DEFAULT 0 CHECK (support_tickets_90d >= 0),
    recency_days INT NOT NULL CHECK (recency_days >= 0),
    frequency_orders_12m INT NOT NULL CHECK (frequency_orders_12m >= 0),
    autopay_enabled BOOLEAN NOT NULL DEFAULT FALSE,
    churned INT NOT NULL CHECK (churned IN (0, 1)),
    updated_at TIMESTAMP NOT NULL DEFAULT NOW()
);

CREATE OR REPLACE VIEW customer_rfm_features AS
SELECT
    customer_id,
    tenure_months,
    contract_type,
    internet_service,
    monthly_charges,
    total_charges,
    discount_pct,
    support_tickets_90d,
    recency_days,
    frequency_orders_12m,
    autopay_enabled,
    churned,
    -- Quintiles / scores RFM (1 = bajo, 5 = alto valor / actividad reciente)
    NTILE(5) OVER (ORDER BY recency_days DESC) AS r_score,
    NTILE(5) OVER (ORDER BY frequency_orders_12m ASC) AS f_score,
    NTILE(5) OVER (ORDER BY total_charges ASC) AS m_score,
    ROUND((monthly_charges * (1.0 - discount_pct / 100.0))::numeric, 2) AS net_monthly_revenue,
    CASE
        WHEN tenure_months < 6 THEN '0-5m (Onboarding)'
        WHEN tenure_months < 18 THEN '6-17m (Growth)'
        WHEN tenure_months < 36 THEN '18-35m (Mature)'
        ELSE '36m+ (Loyal)'
    END AS tenure_cohort
FROM customers;
