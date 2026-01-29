"""Azure ML Model Registry management."""

import json
from datetime import datetime
from typing import Optional

from azure.ai.ml import MLClient
from azure.ai.ml.entities import Model
from azure.identity import DefaultAzureCredential


class ModelRegistry:
    def __init__(
        self,
        subscription_id: str,
        resource_group: str = "rg-inspection-dev",
        workspace: str = "mlw-inspection-dev",
    ):
        self.ml_client = MLClient(
            credential=DefaultAzureCredential(),
            subscription_id=subscription_id,
            resource_group_name=resource_group,
            workspace_name=workspace,
        )

    def register(
        self,
        model_path: str,
        model_name: str,
        model_type: str,
        metrics: dict,
        description: str = "",
    ) -> Model:
        tags = {
            "model_type": model_type,
            "image_auroc": str(metrics.get("image_AUROC", "N/A")),
            "pixel_auroc": str(metrics.get("pixel_AUROC", "N/A")),
            "registered_at": datetime.utcnow().isoformat(),
        }
        model = Model(
            path=model_path,
            name=model_name,
            description=description,
            type="custom_model",
            tags=tags,
            properties={"metrics": json.dumps(metrics), "framework": "anomalib"},
        )
        registered = self.ml_client.models.create_or_update(model)
        print(f"Registered: {registered.name} v{registered.version}")
        return registered

    def get_latest(self, model_name: str) -> Optional[Model]:
        try:
            return self.ml_client.models.get(model_name, label="latest")
        except Exception:
            return None

    def get_best(self, model_name: str, metric: str = "image_AUROC") -> Optional[Model]:
        versions = list(self.ml_client.models.list(name=model_name))
        if not versions:
            return None

        best, best_score = None, 0.0
        for v in versions:
            m = json.loads((v.properties or {}).get("metrics", "{}"))
            score = float(m.get(metric, 0))
            if score > best_score:
                best_score = score
                best = v
        return best

    def promote_to_production(self, model_name: str, version: str):
        model = self.ml_client.models.get(model_name, version=version)
        model.tags["stage"] = "production"
        model.tags["promoted_at"] = datetime.utcnow().isoformat()
        self.ml_client.models.create_or_update(model)
        print(f"Promoted to production: {model_name} v{version}")
