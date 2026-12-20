# Arquitectura, Roadmap y Rigor Matemático (`Churn Intelligence Platform`)

**Lead Architect:** [Guillén Concepción](https://www.linkedin.com/in/guillen-concepcion-25266b127) *(Senior Data Scientist & MLOps Engineer)*  
**Posicionamiento:** **Full Digital Intelligence (IVADO: `Understand → Predict → Decide`)** — Proyecto **Odysseus**

---

## 1. Roadmap por Fases

- **Fase 1 — Infraestructura Base & Seguridad (Completada):** VPC en 2 AZs, EKS `1.31` con IRSA, Access Entries y *control plane logs*, RDS PostgreSQL `15` privado/cifrado, SG restringido al *Cluster Primary SG* y CI/CD con `terraform validate`, `tflint v0.53.0`, `kubeconform` y **Trivy IaC**.
- **Fase 2 — Producto ML End-to-End de 3 Capas (Completada):** ETL idempotente sobre **IBM Telco Customer Churn (Kaggle, `7,043` clientes)** + vista SQL `customer_rfm_features`, entrenamiento con **5-Fold Stratified CV + tuning** (`Baseline → RandomForest → XGBoost`, promovido **`XGBoost (Tuned)`**: `CV PR-AUC=0.6652±0.0198`, `ROC-AUC=0.8449`, `PR-AUC=0.6602`, `Brier=0.1358`, `ECE=0.0193`), API **FastAPI** (`POST /predict` con **SHAP local**, `GET /metrics`, `GET /customers/summary`, `/health`, `/ready`) y Dashboard **Streamlit** (*API-first*, cero acceso directo a DB).
- **Fase 3 — Simulación Probabilística & Decisión (Completada):** Endpoint `POST /simulate` con Monte Carlo vectorizado (**Beta-Bernoulli**), `P(ROI > 0) = 100%`, intervalo `P5–P95` (`$297,310`–`$612,660`), beneficio neto esperado **`$459,333.37`**, `702.5` salvados y curva de optimización del umbral `τ* = 0.35`.
- **Fase 4 — Portafolio Ejecutivo & Auditoría (Completada):** Notebook raíz `00_` con descriptiva `1.5×IQR`, boxplots y pruebas de hipótesis, Canvas AST-driven (`docs/architecture.canvas` + `docs/canvas.html`) y checklist `scripts/ds_project_check.py` (**`30 PASS | 0 FAIL`**).
- **Fase 5 — Producción Enterprise (Completada):** Model Registry ligero con **`SHA-256` real (`v1` champion)** y rollback (`backend/mlops_registry.py`), detector de deriva **`PSI ≥ 0.25`**, trazabilidad **`X-Request-ID`**, verificación de integridad en `/ready`, endpoint **`/prometheus/metrics`**, `monitoring/prometheus.yml` + `monitoring/alerts.yml` y tests dedicados (`tests/test_mlops_phase5.py`).

---

## 2. Diagramas de Arquitectura (Justificación Explícita)

> Se utilizan **C4 (N1 + N2 con límites de red AWS)**, **Proceso E2E**, **Secuencia** y **CI/CD** porque comunican valor de negocio, seguridad de red, flujo de inferencia/simulación y gobernanza sin sobre-diagramar clases UML (N3–N4) innecesarias.

### C4 Nivel 1 — Contexto del Sistema
```mermaid
flowchart LR
    Exec["Ejecutivo / Equipo de Retención"] --> Platform["Churn Intelligence Platform\n(3-Tier AWS EKS + Monte Carlo)"]
    DS["Data Scientist / MLOps Engineer"] --> Platform
    DS --> Repo["GitHub Repository\n(Terraform + K8s + Notebook 00_)"]
    Platform --> AWS["AWS Cloud\n(VPC, EKS, RDS PostgreSQL, KMS/Secrets)"]
    Repo --> CI["GitHub Actions\n(fmt, validate, tflint, kubeconform, Trivy)"]
    Repo --> Pages["GitHub Pages\n(docs/canvas.html AST)"]
```

### C4 Nivel 2 — Contenedores y Aislamiento de Red VPC
```mermaid
flowchart TB
    User["Usuario de Negocio"] -->|"HTTPS / HTTP"| ALB

    subgraph Public["Capa Red Pública (Subredes 10.0.101-102.0/24)"]
        ALB["AWS Application Load Balancer\n(IngressClass: alb)"]
        NAT["NAT Gateway(s)\n(single_nat_gateway toggle)"]
    end

    subgraph PrivateApp["Capa 2: App / Compute (EKS 1.31 — 10.0.1-2.0/24)"]
        FE["Streamlit Dashboard (:8501)\n4 Tabs · non-root · API-only\nProbe: /_stcore/health"]
        API["FastAPI ML Service (:8000)\nnon-root · X-Request-ID\n/predict · /simulate · /metrics\n/ready (SHA-256) · /prometheus/metrics"]
        MODEL["Model Registry (v1 Champion)\nchurn_model.joblib + registry.json\n(XGBoost Tuned + SHAP)"]
        REG["mlops_registry.py\nSHA-256 · PSI>=0.25 · Rollback"]
        PROM["Prometheus & Alerts\nmonitoring/prometheus.yml\nmonitoring/alerts.yml"]
        ETL["K8s Job: etl-rfm-load\nPandas -> RFM Load"]
    end

    subgraph PrivateDB["Capa 1: Datos Aislados (RDS SG = Cluster Primary SG)"]
        DB["Amazon RDS PostgreSQL 15\nStorage Encrypted · Private Only\nTabla: customers\nVista: customer_rfm_features"]
    end

    ALB -->|"/ -> :8501"| FE
    ALB -->|"/predict · /metrics · /simulate"| API
    FE -->|"REST JSON (API_BASE_URL)"| API
    API -->|"joblib.load + SHA-256"| MODEL
    REG --> MODEL
    PROM -.->|"scrape 15s"| API
    API -->|"TCP 5432"| DB
    ETL -->|"TCP 5432"| DB
    PrivateApp -.->|"Egress controlado"| NAT
```

### Diagrama de Proceso E2E (`Understand → Predict → Decide`)
```mermaid
flowchart LR
    subgraph Understand["1. Understand (BI & EDA)"]
        A["etl/etl_pipeline.py\n(7,043 clientes Kaggle)"] --> B["PostgreSQL\ncustomer_rfm_features\n(NTILE(5) RFM)"]
        B --> C["Notebook 00_ & Figures\n(Boxplots 1.5xIQR + Tests)"]
    end

    subgraph Predict["2. Predict (ML Calibrado)"]
        B --> D["backend/train.py\n(Baseline -> RF -> XGB)"]
        D --> E["Promotion Gate\n(PR-AUC + Brier Score)"]
        E --> F["churn_model.joblib\n& model_metrics.json"]
    end

    subgraph Decide["3. Decide (Prescriptiva USD)"]
        F --> G["POST /predict\n(What-If Cliente)"]
        F --> H["POST /simulate\n(Monte Carlo 2,000 iters)"]
        B --> H
        G --> I["Streamlit UI\nAcción + SHAP + E[USD]\nτ* = 0.35"]
        H --> I
    end
```

### Diagrama de Secuencia — Inferencia (`POST /predict`) y Monte Carlo (`POST /simulate`)
```mermaid
sequenceDiagram
    actor U as Usuario (Streamlit)
    participant FE as Frontend :8501
    participant API as FastAPI :8000
    participant M as churn_model.joblib
    participant DB as PostgreSQL :5432

    Note over U,FE: Flujo A — Simulador What-If (Individual)
    U->>FE: Ajusta descuento, contrato, autopay
    FE->>API: POST /predict (Base + Simulado)
    API->>M: predict_proba()
    M-->>API: Probabilidad calibrada
    API-->>FE: risk_tier, E[VAR USD], drivers, acción
    FE-->>U: Gauge + Delta pp + Impacto anual

    Note over U,DB: Flujo B — Simulación Monte Carlo (Cartera)
    U->>FE: Define τ, descuento, aceptación, costo, iters
    FE->>API: POST /simulate (JSON)
    API->>DB: SELECT * FROM customer_rfm_features
    DB-->>API: 7,043 clientes + scores RFM
    API->>M: Scoring base vs contrafactual
    API->>API: Beta(α,β) + Bernoulli + Curva τ (0.20–0.85)
    API-->>FE: P5/P50/P95, P(ROI>0), E[Salvados], τ*
    FE-->>U: Histograma USD + Curva de optimización
```

### Diagrama de CI/CD Shift-Left & Auditoría de Portafolio
```mermaid
flowchart LR
    Commit["git push / PR (main)"] --> GHA["GitHub Actions\nterraform-validate.yml"]
    GHA --> TF["Terraform Job\nfmt · init -backend=false\nvalidate · tflint v0.53.0"]
    GHA --> K8S["Kubernetes Job\nkubeconform -strict\n(k8s/*.yaml)"]
    GHA --> SEC["Security Job\nTrivy IaC Scan\n(HIGH, CRITICAL)"]
    GHA --> PY["Python CI Job\nRuff Check · Pytest\n(6 passed)"]
    Commit --> CHK["scripts/ds_project_check.py\n56 PASS | 0 FAIL"]
    Commit --> AST["scripts/generate_canvas.py\narchitecture.canvas + canvas.html"]
```

---

## 3. Formulación Matemática y Estadística

1. **Detección de Outliers (Auditoría EDA):** regla de Tukey $1.5 \times \text{IQR}$, donde $\text{IQR} = Q_3 - Q_1$.
2. **Selección de Modelo y Calibración:** promoción por **PR-AUC** (resistente al desbalance) con desempate por menor **Brier Score**:
   $$\text{Brier} = \frac{1}{N}\sum_{i=1}^{N}(\hat{p}_i - y_i)^2$$
3. **Simulación Probabilística Monte Carlo (Beneficio Neto):**
   - Tasa de aceptación estocástica en la iteración $s$: $a_s \sim \text{Beta}(\alpha, \beta)$ con media $\mu_a = \text{offer\_acceptance\_rate}$ y concentración $c = 20$.
   - Probabilidad efectiva por cliente $i$ intervenido ($p_i^{\text{base}} \ge \tau$):
     $$p_{i,s}^{\text{eff}} = (1 - a_s)\,p_i^{\text{base}} + a_s\,p_i^{\text{accept}}$$
   - Beneficio neto en horizonte $H$ (meses):
     $$\Pi_s = \sum_{i:\,p_i^{\text{base}} \ge \tau} \left(R_{i,s}^{\text{eff}} - R_{i,s}^{\text{base}}\right) - N_{\tau} \cdot C_{\text{contact}}$$
   - **Criterio de Decisión:** elegir el umbral $\tau^* = \arg\max_{\tau} \mathbb{E}[\Pi(\tau)]$ sujeto a $P(\Pi > 0)$.

---

## 4. Visualizaciones Exportadas
- [01_boxplots_por_contrato.png](../reports/figures/01_boxplots_por_contrato.png)
- [02_comparativa_modelos.png](../reports/figures/02_comparativa_modelos.png)
- [03_feature_importance.png](../reports/figures/03_feature_importance.png)
- [Canvas Interactivo AST (GitHub Pages)](canvas.html) · [JSON Canvas Spec 1.0](architecture.canvas)
