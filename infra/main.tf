resource "aws_ssm_parameter" "model_uri" {
  name  = var.bucket_name
  type  = "String"
  value = "/app/model"
}

import {
  to = aws_s3_bucket.artifacts
  id = "mnist-mlops-ike-artifacts"
}

resource "aws_s3_bucket" "artifacts" {
  bucket = "mnist-mlops-ike-artifacts"
}

import {
  to = aws_ecr_repository.api
  id = "mnist-api"
}

resource "aws_ecr_repository" "api" {
  name = "mnist-api"

  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_cloudwatch_log_group" "api" {
  name              = "/mlops/mnist-api"
  retention_in_days = 7
}