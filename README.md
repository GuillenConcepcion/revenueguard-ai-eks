![RevenueGuard AI Banner](docs/banner.jpg)

# RevenueGuard AI — Predicting & Optimizing Customer Retention with Monte Carlo Economics on AWS EKS

### *End-to-End 3-Tier Decision Intelligence Platform · PostgreSQL RFM → FastAPI/ML → Streamlit What-If → Terraform IaC*

> 💼 **Estrategia:** [RECRUITER_AND_DS_STRATEGY.md](docs/RECRUITER_AND_DS_STRATEGY.md) · **Plan Gerencial (30-60-90d):** [EXECUTIVE_ACTION_PLAN.md](docs/EXECUTIVE_ACTION_PLAN.md) · **Arquitectura:** [ARCHITECTURE_AND_ROADMAP.md](docs/ARCHITECTURE_AND_ROADMAP.md) · **Canvas AST:** [canvas.html](docs/canvas.html) · **Notebooks:** [`00_`](notebooks/00_business_case_eda_inferencia_hipotesis_y_simulacion.ipynb) · [`01_`](notebooks/01_impacto_financiero_clv_y_segmentacion_accionable.ipynb) · [`02_`](notebooks/02_estrategias_desbalance_y_calibracion_probabilistica.ipynb) · [`03_`](notebooks/03_business_analytics_eda_profundo.ipynb)

**RevenueGuard AI** *(Proyecto Odysseus)* entrena, calibra, explica (**SHAP**) y despliega un sistema de retención de clientes sobre el dataset **real de Kaggle `IBM Telco Customer Churn` (7,043 clientes, `11` valores en blanco imputados, `26.54%` churn real)** usando una **arquitectura de 3 capas Cloud-Native**:
- **Capa 1 (Datos & ETL):** `Python (Pandas)` → **PostgreSQL 15** con vista analítica **RFM** (`customer_rfm_features`).
- **Capa 2 (Lógica & ML):** entrenamiento reproducible **Baseline → RandomForest → XGBoost** + API REST **FastAPI** (`POST /predict`, `POST /simulate`, `GET /metrics`, `GET /customers/summary`, `GET /health`, `GET /ready`).
- **Capa 3 (Presentación):** Dashboard interactivo **Streamlit** consumiendo **únicamente** la API FastAPI (cero acceso directo a base de datos) con simulador *What-If* por cliente y **Simulación Probabilística Monte Carlo** sobre toda la cartera en USD.
- **Infraestructura & CI/CD:** **Terraform** (`VPC`, `EKS 1.31`, `RDS PostgreSQL` privado cifrado), manifiestos **Kubernetes** endurecidos y pipeline de GitHub Actions (`terraform validate`, `tflint v0.53.0`, `kubeconform`, **Trivy IaC**).

**Autor:** [Guillén Concepción](https://www.linkedin.com/in/guillen-concepcion-25266b127) *(Senior Data Scientist & MLOps Engineer)*  
**Contacto:** [LinkedIn](https://www.linkedin.com/in/guillen-concepcion-25266b127) | [GitHub](https://github.com/GuillenConcepcion) | `guillenconcepcion@gmail.com`

> 🎬 **Demo Animada:** [Ver Video HD (`docs/demo.mp4`)](docs/demo.mp4)

![RevenueGuard AI Demo](docs/demo.gif)

---

## Motivación y Objetivo de Negocio

La mayoría de los modelos de *churn* en la industria nunca salen de un notebook estático porque responden *"quién se va"* pero no **"a quién intervenir, con qué oferta y cuánto dinero neto se salva"**. Además, los descuentos masivos canibalizan el margen en clientes leales.

**RevenueGuard AI** cierra esa brecha integrando **inferencia estadística, calibración de probabilidad, simulación estocástica Monte Carlo e infraestructura AWS EKS auditada** en un único producto de negocio.

### Resultados Verificados sobre Datos Reales (`IBM Telco Customer Churn` · Kaggle · `7,043` clientes)

| Modelo | 5-Fold CV PR-AUC (mean ± std) | Holdout ROC-AUC | Holdout PR-AUC | Brier Score | ECE (Calibración) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LogisticRegression (Baseline)` | `0.6570 ± 0.0158` | `0.8401` | `0.6338` | `0.1387` | `0.0206` |
| `RandomForest (Tuned)` | `0.6623 ± 0.0205` | `0.8434` | `0.6539` | `0.1365` | `0.0157` |
| **`XGBoost (Tuned)` (Promovido)** | **`0.6652 ± 0.0198`** | **`0.8449`** | **`0.6602`** | **`0.1358`** | **`0.0193`** |

> **Explicabilidad real con `SHAP`:** `POST /predict` calcula contribuciones locales exactas (**`TreeExplainer` / `LinearExplainer`**) por cliente y el dashboard Streamlit muestra tanto el gráfico **SHAP local** como la **importancia global (`mean |SHAP|`)** y la **curva de calibración (`ECE = 0.0193`)**.

### Marco de Inteligencia Digital (IVADO: `Understand → Predict → Decide`)
- **Posicionamiento:** **Full Digital Intelligence** (`Understand + Predict + Decide`)
- **Capacidades de IA:** `Classification`, `Forecast`, `Optimization`, `Automation`
- **Tecnologías Habilitadoras:** `Cloud computing (AWS EKS)`, `Databases / Warehouses (PostgreSQL / RDS)`, `Terraform IaC`

| Bloque | Implementación en el Proyecto |
| :--- | :--- |
| **1. Understand (BI)** | Vista SQL `customer_rfm_features` + EDA con boxplots (`1.5×IQR`) + pestaña de KPIs y cohortes (`GET /customers/summary`). |
| **2. Predict (ML)** | Comparativa **Baseline (`LogisticRegression`) → `RandomForest` → `XGBoost`** sin *leakage* + `GET /metrics` (ROC-AUC, PR-AUC, F1, Brier). |
| **3. Decide (Prescriptiva)** | Simulador *What-If* + **SHAP local** (`POST /predict`) + **Monte Carlo (`POST /simulate`)** con incertidumbre Beta/Bernoulli, `P(ROI > 0) = 100%`, Beneficio Neto Esperado **`$459,333`**, IC 90% (`$297,310`–`$612,660`), **`702.5` salvados** y umbral óptimo **`τ* = 0.35`**. |

---

## Arquitectura (3 Capas en AWS EKS)

```mermaid
flowchart TB
    Users["Ejecutivos / Equipo de Retención"] --> ALB["AWS ALB (IngressClass: alb)"]
    ALB -->|"/ -> :8501"| FE["Capa 3: Presentación\nStreamlit Dashboard (non-root)\nWhat-If · Monte Carlo · RFM · Gobernanza\nSin acceso directo a DB"]
    FE -->|"REST JSON + X-Request-ID"| BE["Capa 2: Lógica y ML\nFastAPI (:8000, non-root)\n/predict · /simulate · /metrics\n/customers/summary · /health\n/ready (SHA-256) · /prometheus/metrics"]
    ALB -->|"/predict · /metrics"| BE
    BE -->|"joblib + SHA-256"| MODEL["Model Registry (v1)\nchurn_model.joblib\n(XGBoost Tuned · ECE 0.0193)"]
    REG["backend/mlops_registry.py\nSHA-256 · PSI>=0.25 · Rollback"] --> MODEL
    PROM["Prometheus & Alerts\nmonitoring/prometheus.yml\nmonitoring/alerts.yml"] -.->|"scrape /prometheus/metrics"| BE
    TRAIN["backend/train.py\n(5-Fold CV + Tuning + SHAP)"] -->|"Promotion Gate\n(CV PR-AUC / Brier)"| REG
    BE -->|"TCP 5432\n(solo Cluster Primary SG)"| RDS["Capa 1: Datos Aislados\nAmazon RDS PostgreSQL 15\nVista SQL: customer_rfm_features"]
    ETL["ETL Job (Pandas)\netl/etl_pipeline.py"] -->|"7,043 clientes Kaggle + RFM"| RDS
    RDS -.-> TRAIN
    CI["GitHub Actions CI/CD\nTerraform · Kubeconform · Trivy\nRuff · Pytest (6 passed)"] -.-> ALB
```

> Ver diagramas completos **C4 (N1 + N2 VPC)**, **Proceso E2E**, **Secuencia (`POST /predict` & `POST /simulate`)** y **CI/CD** en [docs/ARCHITECTURE_AND_ROADMAP.md](docs/ARCHITECTURE_AND_ROADMAP.md) · **Canvas Interactivo AST:** [docs/canvas.html](docs/canvas.html).

---

## Matriz de Selección de Algoritmos

| Modelo | Rol | Trade-off |
| :--- | :--- | :--- |
| `LogisticRegression` | **Baseline lineal rápido** | Alta interpretabilidad, baja latencia; límite ante interacciones no lineales. |
| `RandomForestClassifier` | Ensamble de referencia | Captura no linealidades y es robusto a *outliers*; mayor huella de memoria. |
| `XGBoost` | Gradient Boosting tabular | Alta precisión y calibración en datos tabulares; seleccionado automáticamente por **mejor PR-AUC** (desempate por menor Brier score). |

---

## Estructura del Repositorio

```text
3-tier-app-eks-terraform/
├── .github/workflows/
│   └── terraform-validate.yml    # fmt, validate, tflint, kubeconform, Trivy IaC
├── etl/
│   ├── sql/views.sql             # Tabla customers + vista RFM (NTILE quintiles)
│   ├── etl_pipeline.py           # Ingesta, limpieza y carga idempotente a PostgreSQL
│   └── requirements.txt
├── backend/
│   ├── app/main.py               # FastAPI (/predict, /metrics, /customers/summary, /health, /ready)
│   ├── train.py                  # Baseline -> RandomForest -> XGBoost -> joblib + JSON metrics
│   ├── artifacts/                # churn_model.joblib + model_metrics.json
│   ├── Dockerfile                # Imagen non-root
│   └── requirements.txt
├── frontend/
│   ├── app.py                    # Streamlit (Simulador What-If, Resumen RFM, Gobernanza)
│   ├── Dockerfile                # Imagen non-root
│   └── requirements.txt
├── terraform/
│   ├── versions.tf               # Terraform >= 1.5, backend S3 comentado
│   ├── variables.tf              # Perfiles dev vs prod
│   ├── vpc.tf                    # VPC + etiquetas ALB/EKS
│   ├── eks.tf                    # EKS 1.31 + IRSA + Access Entries + logs
│   ├── rds.tf                    # RDS PostgreSQL 15 cifrado + SG aislado
│   └── outputs.tf
├── k8s/                          # 9 manifiestos endurecidos (non-root, probes HTTP, secrets.example)
├── docs/
│   └── RECRUITER_AND_DS_STRATEGY.md
├── docker-compose.yml            # Stack local completo (db + etl + backend + frontend)
└── README.md
```

---

## Ejecución Local (\$0)

### 1. Generar dataset RFM y entrenar modelo
```bash
pip install -r backend/requirements.txt
python etl/etl_pipeline.py
python backend/train.py
```

### 2. Levantar el stack completo con Podman / Docker Compose
```bash
podman compose up -d --build
```
- **Dashboard Streamlit (What-If):** `http://localhost:8501`
- **API FastAPI (Swagger Docs):** `http://localhost:8000/docs`
- **Métricas del modelo:** `http://localhost:8000/metrics`
- **PostgreSQL 15:** puerto local `5433` (evita colisión con servicios nativos en `5432`)

### 3. MLOps Enterprise (Registry, SHA-256, PSI Drift & Rollback)
```bash
python backend/mlops_registry.py status
python backend/mlops_registry.py check-drift --csv etl/data/customers_clean.csv
python backend/mlops_registry.py rollback --version v1
```

### 4. Auditoría de Publicación (Checklist DS / MLOps)
```bash
python scripts/build_notebook_and_figures.py
python scripts/generate_canvas.py
python scripts/ds_project_check.py   # 56 PASS | 0 FAIL
```

---

## Validación de Infraestructura y Kubernetes (\$0)

```bash
cd terraform
terraform init -backend=false
terraform validate
terraform fmt -check
```

El workflow [.github/workflows/terraform-validate.yml](file:///d:/LabD/Proyecto%20Odysseus/experiments/3-tier-app-eks-terraform/.github/workflows/terraform-validate.yml) automatiza **Terraform**, **TFLint `v0.53.0`**, **kubeconform** y **Trivy IaC** en cada *push* o *pull request*.

---

## Perfil de Variables Terraform (`dev` vs. `prod`)

| Variable | `dev` (Default) | `prod` (Recomendado) |
| :--- | :--- | :--- |
| `single_nat_gateway` | `true` | `false` (1 NAT por AZ) |
| `eks_public_access_cidrs` | `["0.0.0.0/0"]` | CIDRs VPN / oficina |
| `db_multi_az` | `false` | `true` |
| `db_backup_retention_period` | `7` | `14`–`30` |
| `db_deletion_protection` | `false` | `true` |
| `db_skip_final_snapshot` | `true` | `false` |
