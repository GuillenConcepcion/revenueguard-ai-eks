![RevenueGuard AI Banner](docs/banner.jpg)

# RevenueGuard AI — Predicting & Optimizing Customer Retention with Monte Carlo Economics on AWS EKS

### *End-to-End 3-Tier Decision Intelligence Platform · PostgreSQL RFM → FastAPI/ML → Streamlit What-If → Terraform IaC*

[![CI/CD](https://github.com/GuillenConcepcion/revenueguard-ai-eks/actions/workflows/terraform-validate.yml/badge.svg)](https://github.com/GuillenConcepcion/revenueguard-ai-eks/actions)
[![Live Canvas](https://img.shields.io/badge/GitHub%20Pages-Interactive%20AST%20Canvas-0ea5e9)](https://guillenconcepcion.github.io/revenueguard-ai-eks/canvas.html)
[![Dataset](https://img.shields.io/badge/Dataset-IBM%20Telco%20Kaggle%20(7%2C043)-10b981)](etl/data/telco_churn_raw.csv)
[![Audit](https://img.shields.io/badge/DS%2FMLOps%20Audit-57%20PASS%20%7C%200%20FAIL-16a34a)](scripts/ds_project_check.py)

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

## Stack Tecnológico Completo

```mermaid
flowchart TB
    subgraph Data["1. Datos & ETL"]
        D1["IBM Telco Churn\n(Kaggle · 7,043 filas)"]
        D2["Python 3.11 + Pandas"]
        D3["SQLAlchemy 2 + psycopg2"]
        D4["PostgreSQL 15 / Amazon RDS\n(Vista SQL RFM NTILE)"]
    end

    subgraph ML["2. ML, Calibración & XAI"]
        M1["scikit-learn\n(5-Fold CV + Pipelines)"]
        M2["XGBoost (Tuned)\n(Promovido)"]
        M3["RandomForest & LogReg\n(Baseline)"]
        M4["SHAP 0.50\n(Tree / Linear Explainer)"]
        M5["SciPy / NumPy\n(Monte Carlo Beta-Bernoulli)"]
    end

    subgraph App["3. API & Presentación"]
        A1["FastAPI + Uvicorn\n(/predict · /simulate · /ready)"]
        A2["Pydantic v2"]
        A3["Streamlit + Plotly\n(API-only · 4 Tabs)"]
    end

    subgraph Obs["4. MLOps & Observabilidad"]
        O1["Model Registry\n(SHA-256 + Rollback)"]
        O2["PSI Drift Detector\n(Alerta >= 0.25)"]
        O3["Logs JSON +\nX-Request-ID"]
        O4["Prometheus :9090 +\nGrafana :3001 + Alerts"]
    end

    subgraph Infra["5. Cloud-Native, IaC & CI/CD"]
        I1["Terraform >= 1.5\n(VPC · EKS 1.31 · RDS)"]
        I2["Kubernetes\n(non-root · Probes · Ingress ALB)"]
        I3["Podman / Docker Compose"]
        I4["GitHub Actions\n(TFLint · Kubeconform · Trivy)"]
        I5["Ruff · Pytest · AST Canvas\nFFmpeg H.264 / Pillow"]
    end

    Data --> ML --> App --> Obs
    App --> Infra
    Obs --> Infra
```

| Capa | Tecnologías Principales |
| :--- | :--- |
| **Datos & ETL** | `IBM Telco Customer Churn (Kaggle)`, `Python 3.11`, `Pandas`, `SQLAlchemy 2`, `psycopg2`, `PostgreSQL 15 / Amazon RDS` |
| **Machine Learning & XAI** | `scikit-learn` (`StratifiedKFold`, `Grid/RandomizedSearchCV`), `XGBoost`, `RandomForest`, `LogisticRegression`, **`SHAP`**, `SciPy`, `NumPy` |
| **API & Dashboard** | `FastAPI`, `Uvicorn`, `Pydantic v2`, `Streamlit`, `Plotly` (estrictamente *API-first*, cero acceso directo a DB) |
| **Observabilidad & MLOps** | `Model Registry` (`SHA-256`, rollback), **`PSI Drift` (`>= 0.25`)**, logs **JSON** + `X-Request-ID`, `Prometheus v2.55`, `Grafana 11.3`, `alerts.yml` |
| **Cloud-Native & CI/CD** | `Terraform` (`VPC`, `EKS 1.31`, `RDS` cifrado), `Kubernetes`, `Podman / Docker Compose`, `GitHub Actions`, `TFLint`, `kubeconform`, **`Trivy IaC`**, `Ruff`, `Pytest`, `AST Canvas`, `FFmpeg H.264` |

---

## Notebooks Ejecutivos (`00_` – `03_`)

| Notebook | Enfoque | Hallazgo Principal Verificado |
| :--- | :--- | :--- |
| [`00_business_case_eda_inferencia_hipotesis_y_simulacion.ipynb`](notebooks/00_business_case_eda_inferencia_hipotesis_y_simulacion.ipynb) | Business Case, auditoría descriptiva (`1.5×IQR`), boxplots, hipótesis, 5-Fold CV y calibración | **`XGBoost (Tuned)`** promovido (`CV PR-AUC=0.6652±0.0198`, `ROC-AUC=0.8449`, `ECE=0.0193`) |
| [`01_impacto_financiero_clv_y_segmentacion_accionable.ipynb`](notebooks/01_impacto_financiero_clv_y_segmentacion_accionable.ipynb) | CLV perdido, matriz de costo-beneficio, *threshold tuning* en USD, matriz `Riesgo × CLV` y `PSI` | CLV perdido medio **`$1,161.28`** · tuning económico: **`$76,391` → `$119,845`** (`+$43,454` en holdout) |
| [`02_estrategias_desbalance_y_calibracion_probabilistica.ipynb`](notebooks/02_estrategias_desbalance_y_calibracion_probabilistica.ipynb) | 5 estrategias de desbalance (`Natural`, `class_weight`, `Undersampling`, `Oversampling`, `SMOTE`) | *Resampling* sube `Recall` pero degrada **`ECE` entre 5× y 8×** (`0.0183` → `0.09–0.14`) |
| [`03_business_analytics_eda_profundo.ipynb`](notebooks/03_business_analytics_eda_profundo.ipynb) | Heatmaps, correlación `Spearman/Pearson`, boxplots por churn, curva de retención, Pareto y *storytelling* | **`Month-to-month \| Fiber optic`** = **`$100,482/mes`** (**`72.2%`** del MRR perdido) · *bundling* baja churn **`33.4% → 9.0%`** |

---

## Observabilidad, Monitoreo y MLOps Enterprise

- **Trazabilidad & Logs Estructurados:** middleware **`X-Request-ID`** + logs **JSON** por request (`timestamp`, `request_id`, `method`, `path`, `status_code`, `latency_ms`, `model`).
- **Integridad de Artefactos:** `GET /ready` valida en vivo el **`SHA-256` real** de `churn_model.joblib` contra `model_metrics.json` (devuelve `503` ante alteración).
- **Métricas Prometheus (`GET /prometheus/metrics`):** `revenueguard_model_ready`, `revenueguard_http_requests_total`, `revenueguard_predictions_total{risk_tier}`, `revenueguard_inference_latency_ms_avg`, **`revenueguard_inference_latency_ms_p95`** y **`revenueguard_data_drift_psi_max`**.
- **Alertas ([alerts.yml](monitoring/alerts.yml)):** `RevenueGuardApiDown`, `RevenueGuardModelNotReady`, `RevenueGuardHighInferenceP95Latency` (`> 250 ms`) y `RevenueGuardDataDriftDetected` (`PSI >= 0.25`).
- **Dashboards listos:** `Prometheus` (`:9090`) y **`Grafana`** (`:3001`, *provisioning* automático de [revenueguard.json](monitoring/grafana/dashboards/revenueguard.json)) integrados en [docker-compose.yml](docker-compose.yml).

---

## CI/CD Verificado en Verde (GitHub Actions)

![CI/CD Green Status](docs/ci-cd-green.png)

- **Pipeline:** [.github/workflows/terraform-validate.yml](.github/workflows/terraform-validate.yml) — 4 jobs automatizados (`Terraform`, `Kubernetes kubeconform`, `Trivy IaC`, `Python/MLOps CI: Ruff + Pytest + SHA-256 Registry + PSI Drift + 57 PASS | 0 FAIL`).
- **GitHub Pages (Canvas Interactivo AST):** https://guillenconcepcion.github.io/revenueguard-ai-eks/canvas.html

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
revenueguard-ai-eks/
├── .github/workflows/
│   └── terraform-validate.yml    # Terraform, Kubeconform, Trivy IaC, Ruff, Pytest & Audit
├── etl/
│   ├── data/                     # telco_churn_raw.csv (Kaggle) + customers_clean.csv
│   ├── sql/views.sql             # Tabla customers + vista RFM (NTILE quintiles)
│   ├── etl_pipeline.py           # Limpieza real (TotalCharges) y carga idempotente
│   ├── Dockerfile                # Imagen non-root
│   └── requirements.txt
├── backend/
│   ├── app/main.py               # FastAPI (/predict+SHAP, /simulate, /ready SHA-256, /prometheus/metrics)
│   ├── train.py                  # 5-Fold CV + Tuning + ECE + SHAP
│   ├── mlops_registry.py         # Model Registry, SHA-256, PSI drift & rollback CLI
│   ├── artifacts/                # churn_model.joblib, model_metrics.json, registry.json, versions/v1/
│   ├── Dockerfile                # Imagen non-root
│   └── requirements.txt
├── frontend/
│   ├── app.py                    # Streamlit (What-If+SHAP, Monte Carlo, RFM, Gobernanza)
│   ├── Dockerfile                # Imagen non-root
│   └── requirements.txt
├── monitoring/
│   ├── prometheus.yml            # Scrape config (:8000/prometheus/metrics)
│   ├── alerts.yml                # Alertas SLA P95, API down, SHA-256 & PSI >= 0.25
│   └── grafana/                  # Provisioning + dashboard revenueguard.json
├── notebooks/                    # 00_ · 01_ · 02_ · 03_ (Business Case, CLV, Desbalance, Deep EDA)
├── reports/figures/              # 13 figuras ejecutivas exportadas (01–13)
├── scripts/                      # Generadores de notebooks, canvas AST, media HD y ds_project_check.py
├── tests/                        # test_api_and_etl.py + test_mlops_phase5.py (6 passed)
├── terraform/                    # VPC, EKS 1.31, RDS PostgreSQL 15 cifrado (dev/prod)
├── k8s/                          # 9 manifiestos endurecidos (non-root, probes HTTP, secrets.example)
├── docs/                         # banner.jpg, demo.mp4, demo.gif, ci-cd-green.png, canvas.html & docs MD
├── pyproject.toml                # Configuración Ruff reproducible
├── docker-compose.yml            # db + etl + backend + frontend + prometheus + grafana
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

---

## Autor y Credenciales Profesionales

<p align="center">
  <img src="images/guillen_logo.png" alt="Guillén Concepción — Senior Data Scientist & MLOps Engineer" width="140" />
</p>

<h3 align="center">Guillén Concepción</h3>
<p align="center">
  <strong>Senior Data Scientist &amp; MLOps Engineer</strong><br/>
  Experto en diseño, desarrollo y despliegue de soluciones integrales de Inteligencia Artificial orientadas al valor de negocio, desde la investigación (CRISP-DM) hasta sistemas de producción escalables, resilientes y auditables con arquitecturas Cloud-Native y prácticas MLOps.
</p>

<p align="center">
  <a href="https://www.linkedin.com/in/guillen-concepcion-25266b127">
    <img src="https://img.shields.io/badge/LinkedIn-Guill%C3%A9n%20Concepci%C3%B3n-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn" />
  </a>
  <a href="https://github.com/GuillenConcepcion">
    <img src="https://img.shields.io/badge/GitHub-GuillenConcepcion-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub" />
  </a>
  <a href="mailto:guillenconcepcion@gmail.com">
    <img src="https://img.shields.io/badge/Email-guillenconcepcion%40gmail.com-EA4335?style=for-the-badge&logo=gmail&logoColor=white" alt="Email" />
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/License-All%20Rights%20Reserved-red?style=flat-square" alt="All Rights Reserved" />
</p>

> **Aviso de Propiedad Intelectual (Anti-Copia):** Copyright © 2026 **Guillén Concepción**. Todos los derechos reservados — ver [LICENSE](LICENSE). Este repositorio se publica exclusivamente para **revisión de portafolio, evaluación técnica y procesos de selección**. Queda prohibida la copia, redistribución, modificación o uso comercial sin autorización previa por escrito.
