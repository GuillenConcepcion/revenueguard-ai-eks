# 3-Tier Application on AWS EKS (Terraform + Kubernetes)

Infraestructura como Código (IaC) con **Terraform** y manifiestos **Kubernetes** saneados para desplegar una aplicación de **3 capas (React + Flask + PostgreSQL)** en **Amazon EKS** con **RDS privado**.

Basado en el proyecto de referencia [NotHarshhaa/DevOps-Projects — DevOps-Project-36/3-tier-app-eks](https://github.com/NotHarshhaa/DevOps-Projects/tree/master/DevOps-Project-36/3-tier-app-eks), aplicando correcciones de seguridad y buenas prácticas de IaC.

**Autor:** [Guillén Concepción](https://www.linkedin.com/in/guillen-concepcion-25266b127) *(Senior Data Scientist & MLOps Engineer)*  
**Contacto:** [LinkedIn](https://www.linkedin.com/in/guillen-concepcion-25266b127) | [GitHub](https://github.com/GuillenConcepcion) | `guillenconcepcion@gmail.com`

---

## Arquitectura (3 Capas en AWS EKS)

```mermaid
flowchart TB
    Users["Internet Users"] --> ALB["Capa 1: Public Subnets\nApplication Load Balancer (Ingress)"]
    ALB -->|"/ -> :80"| FE["Capa 2: Private Subnets (EKS)\nFrontend (React)"]
    ALB -->|"/api -> :8000"| BE["Capa 2: Private Subnets (EKS)\nBackend (Flask API)"]
    BE -->|"TCP 5432\n(solo Cluster Primary SG)"| RDS["Capa 3: Private Subnets\nAmazon RDS PostgreSQL 15\n(Encrypted)"]
    NAT["NAT Gateway(s)"] --- BE
    NAT --- FE
```

### Perfil de Variables (`dev` vs. `prod`)

| Variable | `dev` (Default) | `prod` (Recomendado) |
| :--- | :--- | :--- |
| `single_nat_gateway` | `true` (ahorro) | `false` (1 NAT por AZ) |
| `eks_public_access_cidrs` | `["0.0.0.0/0"]` | CIDRs VPN / oficina |
| `db_multi_az` | `false` | `true` |
| `db_backup_retention_period` | `7` | `14`–`30` |
| `db_deletion_protection` | `false` | `true` |
| `db_skip_final_snapshot` | `true` | `false` |

---

## Estructura del Repositorio

```text
3-tier-app-eks-terraform/
├── .github/
│   └── workflows/
│       └── terraform-validate.yml
├── backend/
├── docs/
│   └── app-running.png
├── frontend/
│   └── nginx.local.conf
├── terraform/
│   ├── versions.tf
│   ├── variables.tf
│   ├── vpc.tf
│   ├── eks.tf
│   ├── rds.tf
│   └── outputs.tf
├── k8s/
│   ├── namespace.yaml
│   ├── database-service.yaml
│   ├── postgres-local.yaml
│   ├── configmap.yaml
│   ├── secrets.example.yaml
│   ├── migration-job.yaml
│   ├── backend.yaml
│   ├── frontend.yaml
│   └── ingress.yaml
├── docker-compose.yml
├── .gitignore
└── README.md
```

---

## Correcciones Aplicadas vs. Repositorio Original

- **Sin secretos en Git:** se reemplazó `k8s/secrets.yaml` (con contraseñas en Base64) por la plantilla [secrets.example.yaml](file:///d:/LabD/Proyecto%20Odysseus/experiments/3-tier-app-eks-terraform/k8s/secrets.example.yaml) y se excluyó `k8s/secrets.yaml` en `.gitignore`.
- **Sin certificados ni claves privadas versionadas:** se omitieron archivos `.pem`, `.crt` y políticas con ARNs personales del repositorio original.
- **Endpoints y dominios parametrizados:** `REPLACE_WITH_RDS_ENDPOINT` en `database-service.yaml` y `YOUR_DOMAIN` en `backend.yaml` (`ALLOWED_ORIGINS`).
- **Seguridad de red en Terraform:**
  - Etiquetas correctas `kubernetes.io/role/elb` (subredes públicas) y `kubernetes.io/role/internal-elb` (subredes privadas) para **AWS Load Balancer Controller**.
  - `aws_security_group.rds_sg` restringe el puerto `5432` exclusivamente a `module.eks.cluster_primary_security_group_id`.
- **Confiabilidad en Kubernetes:** `busybox:1.36` con versión fijada, `readinessProbe`/`livenessProbe` en `backend` y `frontend`, y `Job` dedicado para migraciones (`migration-job.yaml`).

---

## Validación de Terraform sin Costo (\$0)

No requiere credenciales activas de AWS ni crea recursos reales:

```bash
cd terraform
terraform init -backend=false
terraform validate
terraform fmt -check
```

También se incluye el workflow de CI [.github/workflows/terraform-validate.yml](file:///d:/LabD/Proyecto%20Odysseus/experiments/3-tier-app-eks-terraform/.github/workflows/terraform-validate.yml), que ejecuta automáticamente:
1. **Terraform:** `terraform fmt -check -recursive`, `terraform init -backend=false`, `terraform validate` y `tflint` (`v0.53.0`).
2. **Kubernetes:** validación estricta de esquema con `kubeconform`.
3. **Seguridad IaC:** escaneo de configuraciones con **Trivy** (`HIGH,CRITICAL`).

---

## Demo en Vivo (Podman Compose — \$0)

![Aplicación de 3 capas corriendo localmente](docs/app-running.png)

```bash
podman compose up -d --build
```

- **Frontend (React + Nginx):** `http://localhost:3000`
- **Backend API (Flask + Gunicorn):** `http://localhost:8000/api/topics`
- **PostgreSQL 15:** puerto local `5433` (evita colisión con servicios nativos en `5432`)

> En Windows con Podman 6, si `gvproxy` no reenvía puertos automáticamente, abre el túnel SSH hacia los contenedores con:
> ```powershell
> ssh -N -p 65173 -i "$env:USERPROFILE\.local\share\containers\podman\machine\machine" -L 127.0.0.1:3000:<FRONTEND_IP>:80 -L 127.0.0.1:8000:<BACKEND_IP>:8000 root@127.0.0.1
> ```

---

## Prueba Local en Kubernetes con Kind (\$0)

```bash
kind create cluster --name three-tier-local
kubectl apply -f k8s/namespace.yaml
cp k8s/secrets.example.yaml k8s/secrets.yaml
# Editar k8s/secrets.yaml con valores locales de prueba
kubectl apply -f k8s/configmap.yaml
kubectl apply -f k8s/secrets.yaml
kubectl apply -f k8s/postgres-local.yaml
kubectl apply -f k8s/backend.yaml
kubectl apply -f k8s/frontend.yaml
```

> **Nota:** en AWS EKS, aplica `k8s/database-service.yaml` (apuntando al endpoint RDS de Terraform) en lugar de `k8s/postgres-local.yaml`.

Expón los servicios con `port-forward`:

```bash
kubectl port-forward -n 3-tier-app-eks svc/backend 8000:8000
kubectl port-forward -n 3-tier-app-eks svc/frontend 8080:80
```
