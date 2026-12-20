-- Tabla base y vista analítica de Valor / Engagement (estilo RFM) para IBM Telco Customer Churn (Kaggle)
DROP VIEW IF EXISTS customer_rfm_features;
DROP TABLE IF EXISTS customers;

CREATE TABLE customers (
    customer_id VARCHAR(32) PRIMARY KEY,
    senior_citizen INT NOT NULL CHECK (senior_citizen IN (0, 1)),
    partner INT NOT NULL CHECK (partner IN (0, 1)),
    dependents INT NOT NULL CHECK (dependents IN (0, 1)),
    tenure_months INT NOT NULL CHECK (tenure_months >= 0),
    contract_type VARCHAR(32) NOT NULL,
    internet_service VARCHAR(32) NOT NULL,
    online_security INT NOT NULL CHECK (online_security IN (0, 1)),
    tech_support INT NOT NULL CHECK (tech_support IN (0, 1)),
    paperless_billing INT NOT NULL CHECK (paperless_billing IN (0, 1)),
    autopay_enabled INT NOT NULL CHECK (autopay_enabled IN (0, 1)),
    payment_method VARCHAR(64) NOT NULL,
    services_count INT NOT NULL CHECK (services_count >= 0),
    monthly_charges NUMERIC(10, 2) NOT NULL CHECK (monthly_charges >= 0),
    total_charges NUMERIC(12, 2) NOT NULL CHECK (total_charges >= 0),
    churned INT NOT NULL CHECK (churned IN (0, 1)),
    updated_at TIMESTAMP NOT NULL DEFAULT NOW()
);

CREATE OR REPLACE VIEW customer_rfm_features AS
SELECT
    customer_id,
    senior_citizen,
    partner,
    dependents,
    tenure_months,
    contract_type,
    internet_service,
    online_security,
    tech_support,
    paperless_billing,
    autopay_enabled,
    payment_method,
    services_count,
    monthly_charges,
    total_charges,
    churned,
    -- Quintiles RFM adaptados a suscripción Telco (1 = bajo, 5 = alto valor / retención)
    NTILE(5) OVER (ORDER BY tenure_months ASC) AS r_tenure_score,
    NTILE(5) OVER (ORDER BY services_count ASC) AS f_services_score,
    NTILE(5) OVER (ORDER BY total_charges ASC) AS m_monetary_score,
    ROUND(monthly_charges::numeric, 2) AS net_monthly_revenue,
    CASE
        WHEN tenure_months < 6 THEN '0-5m (Onboarding)'
        WHEN tenure_months < 18 THEN '6-17m (Growth)'
        WHEN tenure_months < 36 THEN '18-35m (Mature)'
        ELSE '36m+ (Loyal)'
    END AS tenure_cohort
FROM customers;
