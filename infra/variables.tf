variable "bucket_name" {
  description = "S3 bucket for model artifacts (created in Session 6)"
  type        = string
}

variable "image_tag" {
  description = "Tag of the mnist-api image in ECR to run"
  type        = string
  default     = "0.2"
}


variable "my_ip" {
description = "Your public IP (curl -s https://checkip.amazonaws.com) — only this IP may call the API"
type = string
} 

variable "github_repo" {
description = "GitHub repo allowed to wear the role: owner@ownerID/repo@repoID (as in the OIDC sub claim)"
type = string
}