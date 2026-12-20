# Arquitectura, Roadmap y Rigor Matemático (`Churn Intelligence Platform`)

**Lead Architect:** [Guillén Concepción](https://www.linkedin.com/in/guillen-concepcion-25266b127) *(Senior Data Scientist & MLOps Engineer)*

---

## 1. Roadmap por Fases

- **Fase 1 — Infraestructura Base & Seguridad (Completada):** VPC en 2 AZs, EKS `1.31` con IRSA y *control plane logs*, RDS PostgreSQL `15` privado/cifrado, SG restringido al *Cluster Primary SG* y CI/CD con `terraform validate`, `tflint v0.53.0`, `kubeconform` y **Trivy IaC**.
- **Fase 2 — Producto ML End-to-End de 3 Capas (Completada):** ETL idempotente + vista SQL `customer_rfm_features`, entrenamiento `Baseline → RandomForest → XGBoost` sin *leakage*, API **FastAPI** (`POST /predict`, `GET /metrics`, `GET /customers/summary`, `/health`, `/ready`) y Dashboard **Streamlit** (*API-first*, sin acceso directo a DB).
- **Fase 3 — Simulación Probabilística & Decisión (Completada):** Endpoint `POST /simulate` con Monte Carlo vectorizado (**Beta-Bernoulli**), `P(ROI > 0)`, intervalo `P5–P95` y curva de optimización del umbral $\tau^*$.
- **Fase 4 — Producción Enterprise (Siguiente paso):** MLflow Model Registry, monitoreo de *drift* (`PSI >= 0.25`) con reentrenamiento automático, métricas Prometheus `/metrics`, TLS con ACM y `NetworkPolicy` interna.

---

## 2. Diagramas de Arquitectura (Justificación Explícita)

> Se utilizan **C4 (N1 + N2)**, **Proceso E2E** y **Secuencia** porque comunican valor de negocio, límites de red y flujo de inferencia/simulación sin sobre-diagramar clases UML (N3–N4) innecesarias.

### C4 Nivel 1 — Contexto del Sistema
```mermaid
flowchart LR
    Exec["Ejecutivo / Equipo Retención"] --> Platform["Churn Intelligence Platform\n(3-Tier AWS EKS)"]
    DataEng["Data / MLOps Engineer"] --> Platform
    Platform --> AWS["AWS Cloud\n(VPC, EKS, RDS, Secrets Manager)"]
    Platform --> CI["GitHub Actions\n(Terraform, Kubeconform, Trivy)"]
```

### C4 Nivel 2 — Contenedores
```mermaid
flowchart TB
    User["Usuario de Negocio"] --> ALB["AWS ALB (Ingress)"]
    ALB -->|"/ -> :8501"| FE["Streamlit Dashboard\n(non-root, API-only)"]
    ALB -->|"/predict · /metrics · /simulate"| API["FastAPI ML Service\n(Uvicorn, non-root)"]
    FE -->|"REST JSON"| API
    API -->|"joblib"| Model["churn_model.joblib\n(Calibrated Pipeline)"]
    API -->|"TCP 5432\n(Cluster Primary SG)"| DB["Amazon RDS PostgreSQL 15\nVista: customer_rfm_features"]
    ETL["ETL Job (Pandas)\netl_pipeline.py"] -->|"Carga limpia + RFM"| DB
```

### Diagrama de Proceso E2E (`Understand → Predict → Decide`)
```mermaid
flowchart LR
    A["1. Ingesta & Limpieza\n(Pandas ETL)"] --> B["2. Vista SQL RFM\n(customer_rfm_features)"]
    B --> C["3. Train & Gate\n(Baseline -> RF -> XGB)"]
    C --> D["4. Artefacto Promovido\n(PR-AUC / Brier Score)"]
    D --> E["5. Inferencia REST\n(POST /predict)"]
    D --> F["6. Monte Carlo\n(POST /simulate)"]
    E --> G["7. Decisión Ejecutiva\n(Streamlit What-If / USD)"]
    F --> G
```

### Diagrama de Secuencia — Simulación Monte Carlo (`POST /simulate`)
```mermaid
sequenceDiagram
    actor U as Usuario (Streamlit)
    participant FE as Frontend :8501
    participant API as FastAPI :8000
    participant DB as PostgreSQL :5432
    U->>FE: Ajusta τ, descuento, aceptación, costo
    FE->>API: POST /simulate (JSON)
    API->>DB: SELECT * FROM customer_rfm_features
    DB-->>API: 2,500 clientes + scores RFM
    API->>API: Scoring base vs contrafactual (joblib)
    API->>API: 2,000 iteraciones Beta-Bernoulli + curva τ
    API-->>FE: Beneficio Neto (P5/P50/P95), P(ROI>0), τ*
    FE-->>U: Histograma USD + Curva de optimización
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
