output "connect_kubectl" {
  description = "Run this once after apply so kubectl talks to the cluster"
  value       = "aws eks update-kubeconfig --region eu-west-2 --name ${module.eks.cluster_name}"
}