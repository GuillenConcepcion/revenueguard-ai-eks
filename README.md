# RevenueGuard AI — Predicting & Optimizing Customer Retention with Monte Carlo Economics on AWS EKS

### *End-to-End 3-Tier Decision Intelligence Platform · PostgreSQL RFM → FastAPI/ML → Streamlit What-If → Terraform IaC*

> 💼 **Estrategia Reclutadores & Staff ML Review:** [docs/RECRUITER_AND_DS_STRATEGY.md](docs/RECRUITER_AND_DS_STRATEGY.md) · **Plan de Acción Gerencial (30-60-90d):** [docs/EXECUTIVE_ACTION_PLAN.md](docs/EXECUTIVE_ACTION_PLAN.md) · **Arquitectura & Rigor Matemático:** [docs/ARCHITECTURE_AND_ROADMAP.md](docs/ARCHITECTURE_AND_ROADMAP.md) · **Canvas Interactivo AST:** [docs/canvas.html](docs/canvas.html) · **Notebook Raíz (`00_`):** [00_business_case_eda_inferencia_hipotesis_y_simulacion.ipynb](notebooks/00_business_case_eda_inferencia_hipotesis_y_simulacion.ipynb)

**RevenueGuard AI** *(Proyecto Odysseus)* lleva un modelo de Machine Learning más allá de un notebook estático hasta convertirlo en un **sistema operativo de decisiones de retención** sobre una **arquitectura de 3 capas Cloud-Native**:
- **Capa 1 (Datos & ETL):** `Python (Pandas)` → **PostgreSQL 15** con vista analítica **RFM** (`customer_rfm_features`).
- **Capa 2 (Lógica & ML):** entrenamiento reproducible **Baseline → RandomForest → XGBoost** + API REST **FastAPI** (`POST /predict`, `POST /simulate`, `GET /metrics`, `GET /customers/summary`, `GET /health`, `GET /ready`).
- **Capa 3 (Presentación):** Dashboard interactivo **Streamlit** consumiendo **únicamente** la API FastAPI (cero acceso directo a base de datos) con simulador *What-If* por cliente y **Simulación Probabilística Monte Carlo** sobre toda la cartera en USD.
- **Infraestructura & CI/CD:** **Terraform** (`VPC`, `EKS 1.31`, `RDS PostgreSQL` privado cifrado), manifiestos **Kubernetes** endurecidos y pipeline de GitHub Actions (`terraform validate`, `tflint v0.53.0`, `kubeconform`, **Trivy IaC**).

**Autor:** [Guillén Concepción](https://www.linkedin.com/in/guillen-concepcion-25266b127) *(Senior Data Scientist & MLOps Engineer)*  
**Contacto:** [LinkedIn](https://www.linkedin.com/in/guillen-concepcion-25266b127) | [GitHub](https://github.com/GuillenConcepcion) | `guillenconcepcion@gmail.com`

---

## Motivación y Objetivo de Negocio

La mayoría de los modelos de *churn* en la industria nunca salen de un notebook estático porque responden *"quién se va"* pero no **"a quién intervenir, con qué oferta y cuánto dinero neto se salva"**. Además, los descuentos masivos canibalizan el margen en clientes leales.

**RevenueGuard AI** cierra esa brecha integrando **inferencia estadística, calibración de probabilidad, simulación estocástica Monte Carlo e infraestructura AWS EKS auditada** en un único producto de negocio.

### Resultados Verificados sobre la Cartera (`2,500` clientes · `$158,067` MRR)

| Indicador / Hallazgo | Valor Medido | Decisión Asociada |
| :--- | :---: | :--- |
| **Tasa de fuga global** | **`23.16%`** | `$505,485.41` de ingreso anual en riesgo sin intervención |
| **Segmento crítico por contrato** | **`35.51%`** (`Month-to-Month`) | 5.6× más fuga que `Two Year` (`6.35%`) → priorizar migración anual |
| **Segmento crítico por antigüedad** | **`42.26%`** (`0-5m Onboarding`) | Intervención temprana antes de consolidar hábito |
| **Modelo promovido (Holdout)** | **`LogisticRegression (Baseline)`** | Superó a RF y XGBoost en `ROC-AUC=0.8622`, `PR-AUC=0.6591`, `Brier=0.1215` |
| **Beneficio Neto Monte Carlo (`τ=0.45`)** | **`$71,737.40`** | IC 90%: `$39,323`–`$101,977` · **`P(ROI > 0) = 100%`** · costo `$7,035` |
| **Umbral óptimo matemático (`τ*`)** | **`0.25`** | Ver playbook completo en [docs/EXECUTIVE_ACTION_PLAN.md](docs/EXECUTIVE_ACTION_PLAN.md) |

### Marco de Inteligencia Digital (IVADO: `Understand → Predict → Decide`)
- **Posicionamiento:** **Full Digital Intelligence** (`Understand + Predict + Decide`)
- **Capacidades de IA:** `Classification`, `Forecast`, `Optimization`, `Automation`
- **Tecnologías Habilitadoras:** `Cloud computing (AWS EKS)`, `Databases / Warehouses (PostgreSQL / RDS)`, `Terraform IaC`

| Bloque | Implementación en el Proyecto |
| :--- | :--- |
| **1. Understand (BI)** | Vista SQL `customer_rfm_features` + EDA con boxplots (`1.5×IQR`) + pestaña de KPIs y cohortes (`GET /customers/summary`). |
| **2. Predict (ML)** | Comparativa **Baseline (`LogisticRegression`) → `RandomForest` → `XGBoost`** sin *leakage* + `GET /metrics` (ROC-AUC, PR-AUC, F1, Brier). |
| **3. Decide (Prescriptiva)** | Simulador *What-If* (`POST /predict`) + **Simulación Monte Carlo (`POST /simulate`)** con incertidumbre Beta/Bernoulli, `P(ROI > 0) = 100%`, Beneficio Neto Esperado **`\$71,737`**, IC 90% (`\$39,323`–`\$101,977`) y umbral óptimo $\tau^* = 0.25$. |

---

## Arquitectura (3 Capas en AWS EKS)

```mermaid
flowchart TB
    Users["Ejecutivos / Equipo de Retención"] --> ALB["AWS ALB (IngressClass: alb)"]
    ALB -->|"/ -> :8501"| FE["Capa 3: Presentación\nStreamlit Dashboard (non-root)\nWhat-If · Monte Carlo · RFM · Gobernanza\nSin acceso directo a DB"]
    FE -->|"REST JSON"| BE["Capa 2: Lógica y ML\nFastAPI (:8000, non-root)\n/predict · /simulate · /metrics\n/customers/summary · /health · /ready"]
    ALB -->|"/predict · /metrics"| BE
    BE -->|"joblib"| MODEL["churn_model.joblib\n(LogisticRegression Baseline)"]
    TRAIN["backend/train.py\n(Baseline -> RF -> XGB)"] -->|"Promotion Gate\n(PR-AUC / Brier)"| MODEL
    BE -->|"TCP 5432\n(solo Cluster Primary SG)"| RDS["Capa 1: Datos Aislados\nAmazon RDS PostgreSQL 15\nVista SQL: customer_rfm_features"]
    ETL["ETL Job (Pandas)\netl/etl_pipeline.py"] -->|"2,500 clientes + RFM"| RDS
    RDS -.-> TRAIN
    CI["GitHub Actions CI/CD\nfmt · validate · tflint\nkubeconform · Trivy IaC"] -.-> ALB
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

### 3. Auditoría de Publicación (Checklist DS / MLOps)
```bash
python scripts/build_notebook_and_figures.py
python scripts/generate_canvas.py
python scripts/ds_project_check.py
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
