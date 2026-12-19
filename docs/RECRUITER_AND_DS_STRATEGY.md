# Estrategia de Alto Impacto: Reclutadores y Revisión Técnica (`Churn Intelligence Platform`)

**Proyecto:** Churn Intelligence Platform — 3-Tier MLOps on AWS EKS (PostgreSQL RFM + FastAPI/XGBoost + Streamlit + Terraform)  
**Lead Architect:** [Guillén Concepción](https://www.linkedin.com/in/guillen-concepcion-25266b127) *(Senior Data Scientist & MLOps Engineer)*  
**Contacto:** [LinkedIn](https://www.linkedin.com/in/guillen-concepcion-25266b127) | [GitHub](https://github.com/GuillenConcepcion) | `guillenconcepcion@gmail.com`

---

## 1. Para Reclutadores / Hiring Managers (Escaneo en 30 segundos)

### Elevator Pitch Ejecutivo
**Churn Intelligence Platform** lleva un modelo de Machine Learning más allá de un notebook estático hasta un producto **end-to-end de 3 capas** listo para **AWS EKS**: ingesta y vista SQL **RFM** en **PostgreSQL**, entrenamiento reproducible **Baseline → RandomForest → XGBoost** expuesto vía **FastAPI** (`POST /predict`, `GET /metrics`), y un **dashboard interactivo Streamlit** (sin acceso directo a DB) con simulador *What-If* cuantificado en **USD salvados**. Todo respaldado por **Terraform**, **Kubernetes** endurecido y CI/CD con **TFLint + kubeconform + Trivy IaC**.

### Bullets en Formato STAR (CV / LinkedIn)
- **Producto ML End-to-End (`Understand → Predict → Decide`):** Diseñé un sistema de retención de clientes de 3 capas (`PostgreSQL RFM → FastAPI/XGBoost → Streamlit`) que evalúa riesgo de fuga calibrado y estima el ingreso anual salvado (`E[USD]`) ante descuentos, autopay o cambio de contrato en tiempo real.
- **Rigor Estadístico & Cero Leakage:** Implementé un pipeline reproducible (`ColumnTransformer` + `Pipeline` + partición estratificada) comparando `LogisticRegression` (*baseline*), `RandomForest` y `XGBoost` con selección objetiva por **PR-AUC** y desempate por **Brier Score**.
- **Cloud-Native IaC & Seguridad Shift-Left:** Codifiqué la infraestructura en AWS EKS (`terraform-aws-modules/vpc` y `eks ~> 20.0`) con RDS PostgreSQL privado y cifrado, contenedores *non-root*, probes HTTP reales (`/health`, `/ready`) y GitHub Actions automatizando `terraform validate`, `tflint`, `kubeconform` y **Trivy IaC**.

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
2. **`etl/etl_pipeline.py` & `etl/sql/views.sql`** → ETL idempotente + vista SQL `customer_rfm_features` (`NTILE(5)`).
3. **`backend/train.py` & `backend/app/main.py`** → entrenamiento sin *leakage*, promoción por `PR-AUC` / `Brier`, FastAPI REST y recomendaciones de negocio.
4. **`frontend/app.py`** → Streamlit consumiendo exclusivamente HTTP REST (`API_BASE_URL`).
5. **`terraform/` + `k8s/` + `.github/workflows/terraform-validate.yml`** → infraestructura, *hardening* y CI/CD.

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
