terraform {
  required_version = ">= 1.5.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }

  # Descomentar y configurar para estado remoto en equipo / producción (S3 + DynamoDB locking)
  # backend "s3" {
  #   bucket         = "REPLACE_WITH_TFSTATE_BUCKET"
  #   key            = "3-tier-app-eks/terraform.tfstate"
  #   region         = "eu-west-1"
  #   dynamodb_table = "REPLACE_WITH_LOCK_TABLE"
  #   encrypt        = true
  # }
}

provider "aws" {
  region = var.aws_region
}
