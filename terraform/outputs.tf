output "namespace" {
  description = "CloudML Ops Kubernetes namespace"
  value       = kubernetes_namespace_v1.cloudml.metadata[0].name
}

output "model_storage_claim" {
  description = "Persistent volume claim for trained models"
  value       = kubernetes_persistent_volume_claim_v1.models.metadata[0].name
}

output "mlflow_storage_claim" {
  description = "Persistent volume claim for MLflow"
  value       = kubernetes_persistent_volume_claim_v1.mlflow.metadata[0].name
}
