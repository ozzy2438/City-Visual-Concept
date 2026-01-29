"""Anomaly detection models using Anomalib (PatchCore, PaDiM)."""

from pathlib import Path
from typing import Literal, Optional

import torch
from anomalib.data import MVTec, Folder
from anomalib.engine import Engine
from anomalib.models import Padim, Patchcore


MODEL_CONFIGS = {
    "patchcore": {
        "backbone": "wide_resnet50_2",
        "layers": ["layer2", "layer3"],
        "coreset_sampling_ratio": 0.1,
        "num_neighbors": 9,
    },
    "patchcore_lite": {
        "backbone": "resnet18",
        "layers": ["layer2", "layer3"],
        "coreset_sampling_ratio": 0.01,
        "num_neighbors": 9,
    },
    "padim": {
        "backbone": "resnet18",
        "layers": ["layer1", "layer2", "layer3"],
    },
}

ModelType = Literal["patchcore", "patchcore_lite", "padim"]


class InspectionAnomalyDetector:
    """Anomaly detector for FM visual inspection."""

    def __init__(
        self,
        model_type: ModelType = "patchcore",
        checkpoint_path: Optional[Path] = None,
    ):
        self.model_type = model_type
        self.config = MODEL_CONFIGS[model_type]
        self.model = self._build_model()
        self.engine: Optional[Engine] = None

        if checkpoint_path:
            self.load_checkpoint(checkpoint_path)

    def _build_model(self):
        if "patchcore" in self.model_type:
            return Patchcore(
                backbone=self.config["backbone"],
                layers=self.config["layers"],
                coreset_sampling_ratio=self.config["coreset_sampling_ratio"],
                num_neighbors=self.config["num_neighbors"],
            )
        return Padim(
            backbone=self.config["backbone"],
            layers=self.config["layers"],
        )

    def prepare_mvtec_datamodule(
        self,
        category: str,
        data_path: str = "./data/mvtec_anomaly_detection",
        image_size: tuple = (256, 256),
        batch_size: int = 32,
    ) -> MVTec:
        return MVTec(
            root=data_path,
            category=category,
            image_size=image_size,
            train_batch_size=batch_size,
            eval_batch_size=batch_size,
            num_workers=4,
        )

    def prepare_custom_datamodule(
        self,
        root: str,
        normal_dir: str = "train/good",
        abnormal_dir: str = "test",
        image_size: tuple = (256, 256),
        batch_size: int = 32,
    ) -> Folder:
        return Folder(
            root=root,
            normal_dir=normal_dir,
            abnormal_dir=abnormal_dir,
            image_size=image_size,
            train_batch_size=batch_size,
            eval_batch_size=batch_size,
        )

    def train(
        self,
        datamodule,
        max_epochs: int = 1,
        output_dir: str = "./results",
        experiment_name: str = "inspection_model",
    ) -> Engine:
        self.engine = Engine(
            max_epochs=max_epochs,
            default_root_dir=output_dir,
            accelerator="auto",
            devices=1,
        )
        self.engine.fit(model=self.model, datamodule=datamodule)
        return self.engine

    def evaluate(self, datamodule) -> dict:
        if self.engine is None:
            raise RuntimeError("Model has not been trained yet.")
        results = self.engine.test(model=self.model, datamodule=datamodule)
        return results[0] if results else {}

    def load_checkpoint(self, checkpoint_path: Path):
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        self.model.load_state_dict(checkpoint["state_dict"])


def train_all_mvtec_categories(
    model_type: ModelType = "patchcore",
    data_path: str = "./data/mvtec_anomaly_detection",
    output_dir: str = "./results",
) -> dict:
    """Train on all 15 MVTec AD categories and return metrics."""
    from src.data.dataset_manager import DatasetManager

    categories = DatasetManager.MVTEC_CATEGORIES
    results = {}

    for category in categories:
        print(f"\n{'=' * 50}")
        print(f"Training: {category}")
        print("=" * 50)

        detector = InspectionAnomalyDetector(model_type=model_type)
        datamodule = detector.prepare_mvtec_datamodule(
            category=category, data_path=data_path,
        )
        detector.train(datamodule=datamodule, output_dir=output_dir, experiment_name=f"mvtec_{category}")
        eval_results = detector.evaluate(datamodule)
        results[category] = eval_results

        auroc = eval_results.get("image_AUROC", "N/A")
        print(f"  {category}: Image AUROC = {auroc}")

    return results


if __name__ == "__main__":
    train_all_mvtec_categories()
