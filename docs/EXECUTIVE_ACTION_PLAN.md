# Plan de Acción Gerencial y Playbook de Retención — `RevenueGuard AI`

**Elaborado por:** [Guillén Concepción](https://www.linkedin.com/in/guillen-concepcion-25266b127) *(Senior Data Scientist & MLOps Engineer)*  
**Audiencia:** VP de Retención, CRO / CFO, Head of Data & Platform Engineering  
**Base de evidencia:** Dataset real **IBM Telco Customer Churn (Kaggle · `7,043` clientes)** en PostgreSQL (`customer_rfm_features`) · MRR neto **`$456,116.60`** · Simulación Monte Carlo (`2,000` iteraciones, horizonte `12m`).

---

## 1. Resumen Ejecutivo (Diagnóstico en 60 segundos)

| Indicador de Cartera (Real Kaggle) | Valor Actual | Implicación Gerencial |
| :--- | :---: | :--- |
| **Clientes activos evaluados** | **`7,043`** | Base real completa con `11` valores imputados en `TotalCharges` |
| **Tasa de fuga global** | **`26.54%`** | `1,869` clientes fugados en el ciclo |
| **MRR neto mensual** | **`$456,116.60`** | Ticket medio `$64.76/cliente/mes` |
| **MRR perdido cada mes (*Revenue Leakage*)** | **`$139,130.85/mes`** | `~$1.67M/año`; **`72.2%`** (`$100,482/mes`) en `Month-to-month \| Fiber optic` |
| **CLV medio perdido por cliente (24m, 65% margen)** | **`$1,161.28`** | Mediana `$1,242.54` · Top 10% (`P90`) `$1,587.61` |
| **Ingreso anual en riesgo (Status Quo)** | **`$2,583,306.51`** | Exposición financiera anual sin intervención focalizada |
| **Beneficio neto Monte Carlo (`τ = 0.45`)** | **`$459,333.37`** | IC 90%: `$297,310`–`$612,660` · **`P(ROI > 0) = 100%`** · `702.5` salvados |
| **Costo operativo de campaña (`3,193` clientes)** | **`$47,895.00`** | Retorno esperado **`9.6×`** sobre el costo de contacto |
| **Umbral óptimo matemático (`τ*`)** | **`0.35`** | Máximo beneficio neto esperado en la curva de sensibilidad |

> **Conclusión ejecutiva:** No intervenir cuesta `~$139.1k/mes` en MRR perdido. En lugar de aplicar descuentos masivos (que destruyen margen en clientes leales), **focalizar intervenciones con `XGBoost (Tuned)` (`ECE = 0.0193`) + explicabilidad `SHAP` + Monte Carlo (`RevenueGuard AI`)** protege ingresos con riesgo mínimo.

---

## 2. Hallazgos Analíticos Clave (Dónde está el dinero)

### A. Fuga por Tipo de Contrato (`χ²` estadísticamente significativo)
| Tipo de Contrato | Clientes | Tasa de Fuga | MRR Promedio | Lectura de Negocio |
| :--- | :---: | :---: | :---: | :--- |
| **`Month-to-month`** | `3,875` (`55.0%`) | **`42.71%`** | `$66.40` | **Concentra el mayor riesgo:** **15.1×** más churn que `Two year`. |
| **`One year`** | `1,473` (`20.9%`) | `11.27%` | `$65.05` | Reducción dramática frente a mensual (`-31.4 pp`). |
| **`Two year`** | `1,695` (`24.1%`) | **`2.83%`** | `$60.77` | Base más estable y predecible de la cartera. |

### B. Fuga por Cohorte de Antigüedad (Riesgo Crítico en Onboarding)
| Cohorte | Clientes | Tasa de Fuga | MRR Promedio | Lectura de Negocio |
| :--- | :---: | :---: | :---: | :--- |
| **`0-5m (Onboarding)`** | `1,371` | **`54.27%`** | `$54.59` | **Máxima vulnerabilidad inicial;** más de la mitad abandona. |
| **`6-17m (Growth)`** | `1,266` | `35.23%` | `$59.68` | Etapa crítica de consolidación de hábito y soporte. |
| **`18-35m (Mature)`** | `1,355` | `22.95%` | `$63.73` | Candidatas a migración anual + Autopay. |
| **`36m+ (Loyal)`** | `3,051` | **`12.06%`** | `$71.90` | **No subsidiar con descuentos agresivos** (evitar canibalización). |

### C. Efecto Protector del *Bundling* (Retención sin Destruir Margen)
- Sin `OnlineSecurity` ni `TechSupport`: **`33.4%`** churn
- Solo `OnlineSecurity`: **`21.3%`** churn · Solo `TechSupport`: **`22.3%`** churn
- **Ambos combinados (`Sec + Tech`):** **`9.0%`** churn (**3.7× menos fuga**)

---

## 3. Playbook Prescriptivo de Retención (Matriz Riesgo × Acción)

| Nivel de Riesgo | Regla `P(churn)` | Acción Recomendada | Canal / Responsable | Meta Operativa |
| :--- | :---: | :--- | :--- | :--- |
| **Alto (`High`)** | `≥ 0.65` | Oferta de contrato **One year + 15% descuento** + **TechSupport / Autopay** + contacto proactivo | Ejecutivo de Retención / CSM | Reducir churn ≥ `20 pp` en cohorte intervenida |
| **Medio (`Medium`)** | `0.35 – 0.64` | Incentivo **Autopay + OnlineSecurity / descuento 5–10%** | Automatización CRM / Email | Convertir ≥ `35%` a contrato anual o Autopay |
| **Bajo (`Low`)** | `< 0.35` | **Sin descuento de retención.** Fidelización y *upselling* | Autoservicio / Producto | Preservar margen bruto y proteger LTV |

---

## 4. Plan de Acción Gerencial (30 – 60 – 90 Días)

| Horizonte | Iniciativa Prioritaria | Responsable | Entregable / Gate de Éxito |
| :--- | :--- | :--- | :--- |
| **Días 1–30 (Piloto Focalizado)** | 1. Ejecutar piloto A/B en **`Month-to-month \| Fiber optic`** (`0–5m`, `P(churn) ≥ 0.45`).<br>2. Testear *bundle* `OnlineSecurity + TechSupport` frente a descuento puro.<br>3. Medir tasa real de aceptación frente al supuesto `Beta(55%)`. | Head of Retention + DS Lead | Primer corte real de **tasa de aceptación**, **churn piloto vs. control** y ROI observado. |
| **Días 31–60 (Escalar & Calibrar)** | 1. Recalibrar `POST /simulate` con tasas de aceptación reales.<br>2. Evaluar expansión del umbral desde `τ = 0.45` hacia `τ* = 0.35`.<br>3. Integrar predicciones y razones **SHAP** semanales al CRM. | Data Science + RevOps | Reducción medible de MRR en fuga y actualización de **PR-AUC / Brier / ECE**. |
| **Días 61–90 (Gobernanza Enterprise)** | 1. Desplegar en AWS EKS con **Terraform (`prod`)** (`Multi-AZ RDS`, `NAT` por AZ, TLS ACM).<br>2. Incorporar **MLflow Model Registry** y alertas de deriva **`PSI ≥ 0.25`**.<br>3. Comité mensual CFO/CRO sobre margen neto retenido. | MLOps + Platform Eng + CFO | SLA `≥ 99.5%`, CI verde (**Ruff + Pytest + TFLint + kubeconform + Trivy**) y reporte LTV. |

---

## 5. Gestión de Riesgos y Supuestos

| Riesgo | Mitigación Implementada / Planificada |
| :--- | :--- |
| **Canibalización de margen** (subsidiar clientes leales) | Prohibir descuentos en clientes `Low (< 0.35)` y medir incrementalidad con grupo de control A/B. |
| **Distorsión de probabilidades por SMOTE / Oversampling** | Demostrado en notebook `02_`: mantener **distribución natural (`ECE = 0.0193`)** y optimizar el umbral económico `τ*`. |
| **Drift de datos / degradación del modelo** | Alerta automática por **`PSI ≥ 0.25`** (notebook `01_`: estable `0.0124` vs. shift `+18%` `0.9403`). |
| **Exposición de datos sensibles** | RDS PostgreSQL privado cifrado, SG restringido al *Cluster Primary SG* de EKS, contenedores *non-root* y Streamlit *API-only*. |
