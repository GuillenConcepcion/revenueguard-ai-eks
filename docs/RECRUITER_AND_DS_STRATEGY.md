# Estrategia de Alto Impacto: Reclutadores y Revisión Técnica (`SkillOps Readiness Platform`)

**Proyecto:** SkillOps Readiness Platform — 3-Tier Cloud-Native Architecture on AWS EKS (Terraform + Kubernetes)  
**Lead Architect:** [Guillén Concepción](https://www.linkedin.com/in/guillen-concepcion-25266b127) *(Senior Data Scientist & MLOps Engineer)*  
**Contacto:** [LinkedIn](https://www.linkedin.com/in/guillen-concepcion-25266b127) | [GitHub](https://github.com/GuillenConcepcion) | `guillenconcepcion@gmail.com`

---

## 1. Para Reclutadores / Hiring Managers (Escaneo en 30 segundos)

### Elevator Pitch Ejecutivo
**SkillOps Readiness Platform** transforma una aplicación clásica de 3 capas (`React + Flask + PostgreSQL`) en un producto **B2B SaaS / BYOC (*Bring Your Own Cloud*)** para evaluar, certificar y acelerar el *onboarding* técnico de equipos DevOps/Cloud. Toda la infraestructura en **AWS EKS** está codificada en **Terraform** con aislamiento de red, cifrado en reposo, CI/CD de seguridad (**TFLint + kubeconform + Trivy IaC**) y verificación local reproducible a costo **\$0** con **Podman Compose** y **Kind**.

- **Propuesta de valor económica (modelo SaaS de referencia):**
  - *Team:* ~**\$19/usuario/mes** · *Enterprise (BYOC + SSO + reportes):* ~**\$49/usuario/mes**.
  - Costo cloud objetivo con *autoscaling* EKS (`min=1, max=3`) y *toggle* `single_nat_gateway`: **< \$2.50/usuario/mes** a escala de 100+ asientos (margen bruto SaaS **> 80%**).
- **Confiabilidad y Seguridad:** disponibilidad objetivo **≥ 99.5%** (Rolling Updates `maxUnavailable: 0` + Multi-AZ RDS en `prod`), probes reales `/api/health` y `/api/ready`, cero secretos en Git y SG de RDS restringido exclusivamente al *Cluster Primary SG* de EKS.

### Bullets en Formato STAR (CV / LinkedIn)
- **Cloud-Native IaC & FinOps:** Diseñé y endurecí la infraestructura de 3 capas en AWS EKS (`terraform-aws-modules/vpc` y `eks ~> 20.0`) con perfiles parametrizados `dev`/`prod` (`single_nat_gateway`, `multi_az`, `deletion_protection`), reduciendo el riesgo de exposición de datos y habilitando despliegue BYOC para clientes regulados con costo objetivo `< $2.50/usuario/mes`.
- **Seguridad Shift-Left en Kubernetes & CI/CD:** Remedié vulnerabilidades de red y secretos heredadas del proyecto de referencia (eliminando credenciales Base64 y certificados `.pem` del repositorio, restringiendo RDS al puerto `5432` desde el SG primario de EKS, añadiendo `securityContext` y probes HTTP `/api/ready`), e implementé un pipeline de GitHub Actions con **`terraform validate`**, **`tflint v0.53.0`**, **`kubeconform`** y **Trivy IaC**.
- **Operación Local Reproducible (\$0):** Construí y ejecuté el stack completo (`PostgreSQL 15 + Flask/Gunicorn + React/Nginx`) en **Podman Compose**, resolviendo colisiones de puerto (`5433:5432`), DNS interno (`nginx.local.conf`) y *port-forwarding* en WSL2, dejando el MVP verificado de extremo a extremo sin costos de nube.

### Guion de Publicación Técnica para LinkedIn
> ¿Cómo convertir una app de 3 capas en Kubernetes en una propuesta **B2B BYOC** lista para producción y auditada a costo **\$0**?
>
> Acabo de publicar **SkillOps Readiness Platform**: una plataforma de evaluación técnica y *onboarding* para equipos DevOps/Cloud (React + Flask + PostgreSQL) desplegada con **Terraform + AWS EKS**.
>
> Lo que endurecí frente a los tutoriales típicos:
> 1. **Aislamiento real de datos:** RDS PostgreSQL cifrado, privado y con SG restringido únicamente al `cluster_primary_security_group_id` de EKS.
> 2. **Cero secretos en Git:** plantillas `secrets.example.yaml`, backend remoto S3 + DynamoDB documentado y eliminación de certificados `.pem` versionados.
> 3. **Confiabilidad y probes reales:** endpoints `/api/health` y `/api/ready` (verificando `SELECT 1` contra PostgreSQL), `securityContext` endurecido y `migration-job.yaml` sin ocultar fallos (`|| true` eliminado).
> 4. **CI/CD Shift-Left:** GitHub Actions ejecutando `terraform fmt/validate`, `tflint v0.53.0`, `kubeconform` y **Trivy IaC**.
> 5. **Demo viva a \$0:** stack completo corriendo localmente con **Podman Compose** y compatible con **Kind**.
>
> La infraestructura como código no se trata de "levantar contenedores", sino de entregar valor de negocio con seguridad, trazabilidad y control de costos desde el día 1.
>
> `#Terraform #Kubernetes #AWS #EKS #DevOps #PlatformEngineering #MLOps`

---

## 2. Para Científicos de Datos / Staff Platform Engineers (Revisión en 5 minutos)

### Mapa Guiado de Auditoría del Repositorio
1. **`README.md`** → propuesta de negocio *SkillOps*, *unit economics*, KPIs, diagrama Mermaid y tabla `dev` vs. `prod`.
2. **`terraform/`** → `versions.tf` (backend S3) → `variables.tf` (perfiles parametrizados) → `vpc.tf` (etiquetas ALB/EKS) → `eks.tf` (`enable_cluster_creator_admin_permissions`, IRSA, control plane logs) → `rds.tf` (cifrado, backups, SG aislado).
3. **`k8s/`** → `namespace.yaml` → `configmap.yaml` / `secrets.example.yaml` → `database-service.yaml` vs. `postgres-local.yaml` → `migration-job.yaml` → `backend.yaml` (`/api/ready` & `/api/health`) → `frontend.yaml` → `ingress.yaml`.
4. **`.github/workflows/terraform-validate.yml`** → validación sin costo de Terraform, K8s y seguridad IaC con Trivy.
5. **`docker-compose.yml` + `frontend/nginx.local.conf` + `backend/app/__init__.py`** → ejecución local verificada y endpoints de observabilidad.

### 6 Preguntas Difíciles de Entrevista Técnica (y Respuestas Senior)

1. **¿Por qué restringir el Security Group de RDS a `module.eks.cluster_primary_security_group_id` en lugar del CIDR de la VPC?**
   - Restringir por CIDR (`10.0.0.0/16`) permite que cualquier recurso comprometido dentro de la VPC (bastión, instancia temporal, otro servicio) alcance el puerto `5432`. Usar el **Security Group primario del clúster EKS** aplica mínimo privilegio a nivel de identidad de red, limitando el acceso únicamente a los nodos gestionados del clúster.

2. **En `terraform-aws-modules/eks/aws ~> 20.0`, ¿qué riesgo existe si omites `enable_cluster_creator_admin_permissions = true`?**
   - A partir de la v20 del módulo (con AWS EKS Access Entries), se reemplaza la dependencia histórica de `aws-auth` ConfigMap. Sin `enable_cluster_creator_admin_permissions = true` (o `access_entries` explícitos), el rol/usuario de Terraform que creó el clúster puede quedar sin permisos de administración `kubectl` tras el despliegue.

3. **¿Cuál es la diferencia práctica entre `/api/health` (`livenessProbe`) y `/api/ready` (`readinessProbe`) en Kubernetes?**
   - `livenessProbe` (`/api/health`) solo valida que el proceso Flask/Gunicorn responda y no esté bloqueado; **no** consulta la base de datos para evitar reinicios en cascada si PostgreSQL sufre un corte temporal. `readinessProbe` (`/api/ready`) sí ejecuta `SELECT 1` contra PostgreSQL y devuelve `503` si la DB cae, retirando el Pod del balanceo de tráfico sin matarlo innecesariamente.

4. **¿Por qué se eliminó `|| true` del comando de `k8s/migration-job.yaml`?**
   - En Kubernetes, un `Job` con `|| true` siempre termina con exit code `0` (`Completed`), incluso si la migración falla por error SQL o falta de permisos. Eso introduce *drift* silencioso de esquema y provoca errores `500` en producción al desplegar nuevo código.

5. **¿Cómo evitas la inconsistencia entre `frontend/nginx.conf` (EKS) y el entorno local en Podman Compose?**
   - `frontend/nginx.conf` mantiene el DNS interno de Kubernetes (`backend.3-tier-app-eks.svc.cluster.local:8000`) para producción, mientras que `docker-compose.yml` monta en solo lectura `frontend/nginx.local.conf` (que proxya a `http://backend:8000/api`). Así se evita mantener dos `Dockerfile` divergentes y se preserva la paridad de imagen.

6. **¿Cómo escalarías este producto hacia el continuo `Understand → Predict → Decide` sin sobreingeniería?**
   - Registrando los intentos de cuestionario en PostgreSQL (`user_id`, `topic_id`, `question_id`, `is_correct`, `latency_ms`, `timestamp`). Con eso: **(1) Understand:** dashboard de *Skill Gap Index* por cohorte; **(2) Predict:** baseline logístico → GBDT calibrado para estimar probabilidad de aprobar certificaciones; **(3) Decide:** recomendación adaptativa que seleccione preguntas maximizando la ganancia esperada de *readiness* por hora de estudio.
