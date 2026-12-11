resource "kubernetes_namespace_v1" "cloudml" {
  metadata {
    name = var.namespace

    labels = {
      "app.kubernetes.io/part-of" = "cloudml-ops"
      "environment"               = "development"
    }
  }

  lifecycle {
    prevent_destroy = true
  }
}

resource "kubernetes_persistent_volume_claim_v1" "models" {
  metadata {
    name      = "cloudml-models-pvc"
    namespace = kubernetes_namespace_v1.cloudml.metadata[0].name
  }

  spec {
    access_modes       = ["ReadWriteOnce"]
    storage_class_name = var.storage_class

    resources {
      requests = {
        storage = var.model_storage_size
      }
    }
  }

  lifecycle {
    prevent_destroy = true
  }
}

resource "kubernetes_persistent_volume_claim_v1" "mlflow" {
  metadata {
    name      = "cloudml-mlflow-pvc"
    namespace = kubernetes_namespace_v1.cloudml.metadata[0].name
  }

  spec {
    access_modes       = ["ReadWriteOnce"]
    storage_class_name = var.storage_class

    resources {
      requests = {
        storage = var.mlflow_storage_size
      }
    }
  }

  lifecycle {
    prevent_destroy = true
  }
}
