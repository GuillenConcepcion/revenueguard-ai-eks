variable "aws_region" {
  description = "Región de AWS"
  type        = string
  default     = "eu-west-1"
}

variable "cluster_name" {
  description = "Nombre del clúster EKS"
  type        = string
  default     = "three-tier-eks-cluster"
}

variable "single_nat_gateway" {
  description = "true para ahorrar costos en dev (1 NAT Gateway); false para HA en prod (1 por AZ)"
  type        = bool
  default     = true
}

variable "eks_public_access_cidrs" {
  description = "CIDRs autorizados para acceder al API Server público de EKS (restringir en prod)"
  type        = list(string)
  default     = ["0.0.0.0/0"]
}

variable "db_name" {
  description = "Nombre inicial de la base de datos"
  type        = string
  default     = "postgres"
}

variable "db_username" {
  description = "Usuario administrador de RDS"
  type        = string
  default     = "postgresadmin"
}

variable "db_password" {
  description = "Contraseña de RDS (no hardcodear en Git)"
  type        = string
  sensitive   = true
}

variable "db_multi_az" {
  description = "Habilitar despliegue Multi-AZ en RDS (true recomendado en prod)"
  type        = bool
  default     = false
}

variable "db_backup_retention_period" {
  description = "Días de retención de backups automáticos en RDS"
  type        = number
  default     = 7
}

variable "db_deletion_protection" {
  description = "Protección contra borrado accidental de la base de datos"
  type        = bool
  default     = false
}

variable "db_skip_final_snapshot" {
  description = "Omitir snapshot final al destruir RDS (true solo en dev/lab)"
  type        = bool
  default     = true
}
