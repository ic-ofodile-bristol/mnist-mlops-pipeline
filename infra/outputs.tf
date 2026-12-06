output "ecr_repository_url" {
  description = "Address to tag and push the image to"
  value       = aws_ecr_repository.api.repository_url
}