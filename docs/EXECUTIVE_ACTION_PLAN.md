# Plan de Acción Gerencial y Playbook de Retención — `RevenueGuard AI`

**Elaborado por:** [Guillén Concepción](https://www.linkedin.com/in/guillen-concepcion-25266b127) *(Senior Data Scientist & MLOps Engineer)*  
**Audiencia:** VP de Retención, CRO / CFO, Head of Data & Platform Engineering  
**Base de evidencia:** Cartera de `2,500` clientes (`customer_rfm_features` en PostgreSQL) · MRR neto `$158,067.29` · Simulación Monte Carlo (`2,000` iteraciones, horizonte `12m`).

---

## 1. Resumen Ejecutivo (Diagnóstico en 60 segundos)

| Indicador de Cartera | Valor Actual | Implicación Gerencial |
| :--- | :---: | :--- |
| **Clientes activos evaluados** | `2,500` | Base total analizada con métricas RFM (`NTILE(5)`) |
| **Tasa de fuga global** | **`23.16%`** | ~`579` clientes en riesgo de abandono en el ciclo |
| **MRR neto mensual** | **`$158,067.29`** | Ticket medio `$63.23/cliente/mes` |
| **Ingreso anual en riesgo (Status Quo)** | **`$505,485.41`** | Exposición financiera anual sin intervención focalizada |
| **Beneficio neto esperado (`τ = 0.45`)** | **`$71,737.40`** | IC 90%: `$39,323.06` – `$101,977.35` · **`P(ROI > 0) = 100%`** |
| **Costo operativo de campaña (`469` clientes)** | **`$7,035.00`** | Retorno esperado > `10x` sobre el costo de contacto |
| **Umbral óptimo matemático (`τ*`)** | **`0.25`** | Máximo beneficio neto esperado en la curva de sensibilidad |

> **Conclusión ejecutiva:** No intervenir cuesta `~$505k/año` en ingreso expuesto. En lugar de aplicar descuentos masivos (que destruyen margen en clientes leales), **focalizar intervenciones por probabilidad calibrada y valor esperado (`RevenueGuard AI`)** protege ingresos con riesgo mínimo de pérdida.

---

## 2. Hallazgos Analíticos Clave (Dónde está el dinero)

### A. Fuga por Tipo de Contrato (`χ²` estadísticamente significativo)
| Tipo de Contrato | Clientes | Tasa de Fuga | MRR Promedio | Lectura de Negocio |
| :--- | :---: | :---: | :---: | :--- |
| **`Month-to-Month`** | `1,304` (`52.2%`) | **`35.51%`** | `$62.89` | **Concentra el mayor riesgo:** 5.6× más churn que `Two Year`. |
| **`One Year`** | `613` (`24.5%`) | `12.89%` | `$63.46` | Reducción dramática de fuga frente a mensual. |
| **`Two Year`** | `583` (`23.3%`) | **`6.35%`** | `$63.74` | Base más estable y rentable de la cartera. |

### B. Fuga por Cohorte de Antigüedad (Riesgo Crítico en Onboarding)
| Cohorte | Clientes | Tasa de Fuga | Score M (RFM) | Lectura de Negocio |
| :--- | :---: | :---: | :---: | :--- |
| **`0-5m (Onboarding)`** | `168` | **`42.26%`** | `1.00` | Máxima vulnerabilidad inicial; urge intervención temprana. |
| **`6-17m (Growth)`** | `417` | `32.13%` | `1.41` | Etapa crítica de consolidación de hábito y soporte. |
| **`18-35m (Mature)`** | `644` | `25.00%` | `2.64` | Fuga media; candidatas a migración anual / autopay. |
| **`36m+ (Loyal)`** | `1,271` | **`16.76%`** | `3.97` | **No subsidiar con descuentos agresivos** (evitar canibalización). |

---

## 3. Playbook Prescriptivo de Retención (Matriz Riesgo × Acción)

| Nivel de Riesgo | Regla `P(churn)` | Acción Recomendada | Canal / Responsable | Meta Operativa |
| :--- | :---: | :--- | :--- | :--- |
| **Alto (`High`)** | `≥ 0.65` | Oferta de contrato **One Year + 15% descuento** + activación **Autopay** + contacto proactivo de soporte | Ejecutivo de Retención / CSM | Reducir churn ≥ `20 pp` en cohorte intervenida |
| **Medio (`Medium`)** | `0.35 – 0.64` | Incentivo **Autopay + 5–10% descuento** + encuesta de satisfacción / revisión de tickets | Automatización CRM / Email | Convertir ≥ `35%` a contrato anual o Autopay |
| **Bajo (`Low`)** | `< 0.35` | **Sin descuento de retención.** Mantener experiencia y evaluar *upselling* / referidos | Autoservicio / Producto | Preservar margen bruto y proteger LTV |

---

## 4. Plan de Acción Gerencial (30 – 60 – 90 Días)

| Horizonte | Iniciativa Prioritaria | Responsable | Entregable / Gate de Éxito |
| :--- | :--- | :--- | :--- |
| **Días 1–30 (Estabilizar & Piloto)** | 1. Ejecutar piloto A/B con clientes `Month-to-Month` de `0–5m` y `P(churn) ≥ 0.45` (`469` clientes).<br>2. Validar tasas reales de aceptación frente al supuesto `Beta(55%)`.<br>3. Activar seguimiento de tickets de soporte (`support_tickets_90d ≥ 3`). | Head of Retention + DS Lead | Primer corte real de **tasa de aceptación**, **churn del grupo piloto vs. control** y ROI observado. |
| **Días 31–60 (Escalar & Optimizar)** | 1. Recalibrar `POST /simulate` con tasas de aceptación reales.<br>2. Evaluar expansión controlada del umbral desde `τ = 0.45` hacia `τ* = 0.25` según capacidad de presupuesto y margen.<br>3. Automatizar disparo semanal de listas priorizadas vía CRM. | Data Science + RevOps | Reducción medible de ingreso en riesgo y actualización de **Brier Score / PR-AUC** con datos frescos. |
| **Días 61–90 (Gobernanza Enterprise)** | 1. Desplegar infraestructura AWS EKS con **Terraform (`prod`)** (`Multi-AZ RDS`, `NAT` por AZ, TLS ACM).<br>2. Incorporar **MLflow Model Registry** y monitoreo de *drift* (`PSI ≥ 0.25`) con *auto-retrain*.<br>3. Establecer comité mensual CFO/CRO sobre margen retenido neto. | MLOps + Platform Eng + CFO | SLA `≥ 99.5%`, auditoría CI/CD verde (**Trivy + kubeconform + tflint**) y reporte ejecutivo mensual de LTV salvado. |

---

## 5. Gestión de Riesgos y Supuestos

| Riesgo | Mitigación Implementada / Planificada |
| :--- | :--- |
| **Canibalización de margen** (dar descuento a quien no se iba a ir) | Prohibir descuentos en clientes `Low (< 0.35)` y validar incrementalidad con grupo de control A/B. |
| **Incertidumbre en aceptación de la oferta** | Simulación Monte Carlo con distribución **`Beta(α, β)`** (no solo un promedio determinístico) reportando `P5`, `P50`, `P95` y `P(ROI > 0)`. |
| **Drift de datos / degradación del modelo** | Monitoreo de métricas de calibración (`Brier Score`), `PR-AUC` y umbral de reentrenamiento por `PSI ≥ 0.25`. |
| **Exposición de datos sensibles de clientes** | RDS PostgreSQL privado y cifrado, SG restringido al *Cluster Primary SG* de EKS, contenedores *non-root* y cero acceso directo a DB desde Streamlit. |
| **Datos sintéticos en el MVP** | El esquema SQL, el pipeline ETL, la API FastAPI y el motor Monte Carlo están listos para conectar un dataset real/CRM con cambio únicamente de fuente en `etl/etl_pipeline.py`. |
