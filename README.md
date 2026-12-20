# Churn Intelligence Platform — 3-Tier MLOps on AWS EKS (Terraform + FastAPI + Streamlit)

> 💼 **Estrategia de Portafolio (Reclutadores & Staff ML Review):** [docs/RECRUITER_AND_DS_STRATEGY.md](docs/RECRUITER_AND_DS_STRATEGY.md)

Producto de Machine Learning de extremo a extremo (más allá de un notebook estático) desplegado sobre una **arquitectura de 3 capas Cloud-Native**:
- **Capa 1 (Datos & ETL):** `Python (Pandas)` → **PostgreSQL 15** con vista analítica **RFM** (`customer_rfm_features`).
- **Capa 2 (Lógica & ML):** entrenamiento reproducible **Baseline → RandomForest → XGBoost** + API REST **FastAPI** (`POST /predict`, `POST /simulate`, `GET /metrics`, `GET /customers/summary`, `GET /health`, `GET /ready`).
- **Capa 3 (Presentación):** Dashboard interactivo **Streamlit** consumiendo **únicamente** la API FastAPI (cero acceso directo a base de datos) con simulador *What-If* por cliente y **Simulación Probabilística Monte Carlo** sobre toda la cartera en USD.
- **Infraestructura & CI/CD:** **Terraform** (`VPC`, `EKS 1.31`, `RDS PostgreSQL` privado cifrado), manifiestos **Kubernetes** endurecidos y pipeline de GitHub Actions (`terraform validate`, `tflint v0.53.0`, `kubeconform`, **Trivy IaC**).

**Autor:** [Guillén Concepción](https://www.linkedin.com/in/guillen-concepcion-25266b127) *(Senior Data Scientist & MLOps Engineer)*  
**Contacto:** [LinkedIn](https://www.linkedin.com/in/guillen-concepcion-25266b127) | [GitHub](https://github.com/GuillenConcepcion) | `guillenconcepcion@gmail.com`

---

## Motivación y Objetivo de Negocio

Las empresas de suscripción (Telco, SaaS, Fintech) pierden ingresos recurrentes (MRR) cuando detectan la fuga de clientes demasiado tarde o aplican descuentos indiscriminados. Este producto traduce predicciones calibradas en **decisiones de retención cuantificadas en USD**.

### Marco de Inteligencia Digital (IVADO: `Understand → Predict → Decide`)
| Bloque | Implementación en el Proyecto |
| :--- | :--- |
| **1. Understand (BI)** | Vista SQL `customer_rfm_features` + pestaña de KPIs y cohortes (`GET /customers/summary`). |
| **2. Predict (ML)** | Comparativa **Baseline (`LogisticRegression`) → `RandomForest` → `XGBoost`** sin *leakage* + `GET /metrics` (ROC-AUC, PR-AUC, F1, Brier). |
| **3. Decide (Prescriptiva)** | Simulador *What-If* (`POST /predict`) + **Simulación Monte Carlo (`POST /simulate`)** con incertidumbre Beta/Bernoulli, `P(ROI > 0)`, intervalo `P5–P95` y curva de optimización del umbral $\tau^*$ en USD. |

---

## Arquitectura (3 Capas en AWS EKS)

```mermaid
flowchart TB
    Users["Ejecutivos / Equipo de Retención"] --> ALB["Application Load Balancer (Ingress)"]
    ALB -->|"/ -> :8501"| FE["Capa 3: Presentación\nStreamlit Dashboard (What-If)\nSin acceso directo a DB"]
    FE -->|"REST JSON"| BE["Capa 2: Lógica y ML\nFastAPI + XGBoost/Baseline\n/predict · /metrics · /ready"]
    ALB -->|"/predict · /metrics"| BE
    BE -->|"TCP 5432\n(solo Cluster Primary SG)"| RDS["Capa 1: Datos\nAmazon RDS PostgreSQL 15\nVista SQL: customer_rfm_features"]
    ETL["ETL Job (Pandas)\netl/etl_pipeline.py"] -->|"Carga limpia + RFM"| RDS
```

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
