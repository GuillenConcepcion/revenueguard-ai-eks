# Estrategia de Alto Impacto: Reclutadores y Revisión Técnica (`RevenueGuard AI`)

**Proyecto:** **RevenueGuard AI** — *Predicting & Optimizing Customer Retention with Monte Carlo Economics on AWS EKS* (Odysseus)  
**Plan de Acción Gerencial:** [EXECUTIVE_ACTION_PLAN.md](EXECUTIVE_ACTION_PLAN.md)  
**Lead Architect:** [Guillén Concepción](https://www.linkedin.com/in/guillen-concepcion-25266b127) *(Senior Data Scientist & MLOps Engineer)*  
**Contacto:** [LinkedIn](https://www.linkedin.com/in/guillen-concepcion-25266b127) | [GitHub](https://github.com/GuillenConcepcion) | `guillenconcepcion@gmail.com`

---

## 1. Para Reclutadores / Hiring Managers (Escaneo en 30 segundos)

### Elevator Pitch Ejecutivo
**RevenueGuard AI** lleva un modelo de Machine Learning más allá de un notebook estático hasta un producto **end-to-end de 3 capas** listo para **AWS EKS** sobre el dataset **real de Kaggle `IBM Telco Customer Churn` (`7,043` clientes)**: ingesta y vista SQL **RFM** en **PostgreSQL**, entrenamiento reproducible con **5-Fold Stratified CV + tuning (`XGBoost (Tuned)`, `CV PR-AUC=0.6652±0.0198`, `ROC-AUC=0.8449`, `Brier=0.1358`, `ECE=0.0193`)** expuesto vía **FastAPI** (`POST /predict` con **SHAP local**, `POST /simulate`, `GET /metrics`), **plan gerencial 30–60–90 días** (`docs/EXECUTIVE_ACTION_PLAN.md`) y un **dashboard interactivo Streamlit** (cero acceso directo a DB) con simulador *What-If* y **Monte Carlo Beta-Bernoulli (`$459,333` de beneficio neto esperado, `P(ROI>0)=100%`, `τ*=0.35`)**. Todo respaldado por **Terraform**, **Kubernetes** endurecido y CI/CD con **Ruff + Pytest + TFLint + kubeconform + Trivy IaC**.

### Bullets en Formato STAR (CV / LinkedIn)
- **Producto ML & Simulación Prescriptiva (`Understand → Predict → Decide`):** Diseñé **RevenueGuard AI (Odysseus)** de 3 capas (`PostgreSQL RFM → FastAPI/XGBoost/SHAP → Streamlit`) sobre `7,043` clientes reales (**Kaggle IBM Telco**), incorporando un motor **Monte Carlo Beta-Bernoulli (`POST /simulate`)** que cuantificó **`$459,333` de beneficio neto esperado (12m)** (`P5–P95: $297,310–$612,660`, `P(ROI>0) = 100%`, `702.5` salvados, `τ* = 0.35`).
- **Rigor Estadístico, Calibración & SHAP:** Evalué 5-Fold Stratified CV + tuning (`XGBoost (Tuned)`: `CV PR-AUC=0.6652±0.0198`, `ROC-AUC=0.8449`, `ECE=0.0193`), 5 estrategias de desbalance demostrando que *resampling* degrada `ECE` 5–8× (notebook `02_`), optimización de umbral en USD (`+$43,454` en holdout, notebook `01_`), *Revenue Leakage* (`$100,482/mes` en `Month-to-month | Fiber optic`, notebook `03_`) y **SHAP local/global**.
- **Cloud-Native IaC, AST Canvas & CI/CD Shift-Left:** Codifiqué AWS EKS con Terraform + RDS privado cifrado, contenedores *non-root*, probes HTTP reales (`/health`, `/ready`), **Canvas interactivo generado por Python `ast`** (`docs/canvas.html`), checklist auditable (`ds_project_check.py`) y GitHub Actions (`tflint`, `kubeconform`, **Trivy IaC**).

### Guion de Publicación Técnica para LinkedIn
> Un modelo de Machine Learning en un notebook no retiene clientes. Un producto desplegado de extremo a extremo, sí.
>
> Acabo de publicar **Churn Intelligence Platform**: una arquitectura de **3 capas lista para AWS EKS**:
> 1. **Capa de Datos (`PostgreSQL 15` + ETL Pandas):** ingesta idempotente y vista SQL **RFM** (`Recency, Frequency, Monetary`) con cohortes de antigüedad.
> 2. **Capa de Lógica & ML (`FastAPI` + `XGBoost`):** comparativa *Baseline (`LogisticRegression`) → `RandomForest` → `XGBoost`* sin *leakage*, artefacto `joblib` y endpoints `POST /predict`, `GET /metrics`, `GET /health` y `GET /ready`.
> 3. **Capa de Presentación (`Streamlit`):** simulador *What-If* en tiempo real que **solo** consume la API FastAPI (cero acceso directo a DB) y cuantifica el impacto en **USD**.
> 4. **Infraestructura & Seguridad (`Terraform` + `K8s` + `CI/CD`):** VPC/EKS/RDS cifrado, contenedores *non-root*, `securityContext` endurecido y pipeline con `terraform validate`, `tflint`, `kubeconform` y **Trivy IaC**.
>
> `#MachineLearning #MLOps #FastAPI #XGBoost #Streamlit #Terraform #Kubernetes #AWS #EKS`

---

## 2. Para Científicos de Datos / Staff ML Engineers (Revisión en 5 minutos)

### Mapa Guiado de Auditoría del Repositorio
1. **`README.md`** → propuesta de negocio, ciclo IVADO (`Understand → Predict → Decide`), diagrama Mermaid y matriz de algoritmos.
2. **`notebooks/00_business_case_eda_inferencia_hipotesis_y_simulacion.ipynb`** → auditoría descriptiva, boxplots (`1.5×IQR`), pruebas de hipótesis, selección de modelos y Monte Carlo.
3. **`docs/ARCHITECTURE_AND_ROADMAP.md` & `docs/canvas.html`** → C4 (N1+N2), E2E, Secuencia, formulación matemática y canvas AST interactivo.
4. **`etl/etl_pipeline.py` & `etl/sql/views.sql`** → ETL idempotente + vista SQL `customer_rfm_features` (`NTILE(5)`).
5. **`backend/train.py` & `backend/app/main.py`** → entrenamiento sin *leakage*, promoción por `PR-AUC` / `Brier`, FastAPI REST (`/predict`, `/simulate`, `/metrics`).
6. **`frontend/app.py`** → Streamlit consumiendo exclusivamente HTTP REST (`API_BASE_URL`).
7. **`terraform/` + `k8s/` + `.github/workflows/terraform-validate.yml` + `scripts/ds_project_check.py`** → infraestructura, *hardening*, CI/CD y checklist auditable.

### 6 Preguntas Difíciles de Entrevista Técnica (y Respuestas Senior)

1. **¿Por qué elegir el modelo ganador por `PR-AUC` y desempate por `Brier Score` en vez de `Accuracy`?**
   - En fuga de clientes suele haber desbalance de clases; `Accuracy` premia predecir siempre la clase mayoritaria. `PR-AUC` evalúa la precisión sobre la clase positiva (*churn*), y `Brier Score` asegura **probabilidades bien calibradas** para calcular valor esperado en USD (`MRR × 12 × P(churn)`).

2. **¿Cómo garantizas cero *data leakage* en `backend/train.py`?**
   - La partición `train_test_split(..., stratify=y)` ocurre **antes** de ajustar `StandardScaler` y `OneHotEncoder`, y todo vive encapsulado dentro de un `sklearn.pipeline.Pipeline`. Además, `permutation_importance` se calcula estrictamente sobre el conjunto de *holdout*.

3. **¿Por qué Streamlit no se conecta directamente a PostgreSQL?**
   - Para mantener separación estricta de capas (arquitectura *API-first*): evita duplicar reglas de negocio/credenciales de base de datos en el frontend, facilita escalar API y UI por separado en EKS y permite que otros clientes (CRM, React, mobile) consuman el mismo `POST /predict`.

4. **¿Qué diferencia hay entre `/health` (`livenessProbe`) y `/ready` (`readinessProbe`) en `backend/app/main.py`?**
   - `/health` solo confirma que `uvicorn/FastAPI` está vivo (sin consultar DB, evitando reinicios en cascada). `/ready` verifica tanto que el artefacto `churn_model.joblib` esté cargado en memoria **como** que PostgreSQL responda a `SELECT 1`.

5. **¿Por qué el Security Group de RDS permite tráfico solo desde `module.eks.cluster_primary_security_group_id`?**
   - Aplicar mínimo privilegio por identidad de red en lugar de abrir el CIDR completo de la VPC (`10.0.0.0/16`) impide accesos laterales desde cualquier otra instancia comprometida.

6. **¿Cómo evolucionarías el seguimiento de modelos y el *retraining* en producción?**
   - Registrar experimentos/versiones en **MLflow**, monitorear *data drift* en las features RFM con **PSI** (`PSI >= 0.25` como umbral de disparo) y ejecutar un `CronJob` de *retraining* con *promotion gate* (solo promueve si supera al campeón actual en `PR-AUC` y `Brier Score`).
