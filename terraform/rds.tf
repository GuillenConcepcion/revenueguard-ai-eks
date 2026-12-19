resource "aws_security_group" "rds_sg" {
  name        = "${var.cluster_name}-rds-sg"
  description = "Permite trafico PostgreSQL solo desde el cluster EKS"
  vpc_id      = module.vpc.vpc_id

  # Solo el Cluster Primary SG de EKS puede acceder al puerto 5432
  ingress {
    description     = "PostgreSQL desde nodos/cluster EKS"
    from_port       = 5432
    to_port         = 5432
    protocol        = "tcp"
    security_groups = [module.eks.cluster_primary_security_group_id]
  }
}

resource "aws_db_subnet_group" "rds_subnet_group" {
  name       = "${var.cluster_name}-db-subnet-group"
  subnet_ids = module.vpc.private_subnets
}

resource "aws_db_instance" "postgres" {
  identifier                   = "${var.cluster_name}-postgres"
  engine                       = "postgres"
  engine_version               = "15"
  instance_class               = "db.t3.small"
  allocated_storage            = 20
  storage_type                 = "gp3"
  storage_encrypted            = true
  db_name                      = var.db_name
  username                     = var.db_username
  password                     = var.db_password
  db_subnet_group_name         = aws_db_subnet_group.rds_subnet_group.name
  vpc_security_group_ids       = [aws_security_group.rds_sg.id]
  publicly_accessible          = false
  multi_az                     = var.db_multi_az
  backup_retention_period      = var.db_backup_retention_period
  auto_minor_version_upgrade   = true
  performance_insights_enabled = true
  deletion_protection          = var.db_deletion_protection
  skip_final_snapshot          = var.db_skip_final_snapshot
  final_snapshot_identifier    = var.db_skip_final_snapshot ? null : "${var.cluster_name}-postgres-final"
}
