
resource "aws_s3_bucket" "artifacts" {
  bucket = var.bucket_name
}

resource "aws_ecr_repository" "api" {
  name = "mnist-api"

  image_scanning_configuration {
    scan_on_push = true
  }
}

