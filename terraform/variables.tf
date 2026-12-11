variable "namespace" {
  description = "Namespace for the CloudML Ops platform"
  type        = string
  default     = "cloudml-ops"
}

variable "storage_class" {
  description = "Kubernetes persistent storage class"
  type        = string
  default     = "hostpath"
}

variable "model_storage_size" {
  description = "Persistent storage capacity for trained models"
  type        = string
  default     = "1Gi"
}

variable "mlflow_storage_size" {
  description = "Persistent storage capacity for MLflow"
  type        = string
  default     = "5Gi"
}
