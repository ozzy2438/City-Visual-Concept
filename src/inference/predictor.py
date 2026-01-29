"""Production inference pipeline: image → defect score + heatmap + action recommendation."""

import json
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch


class SeverityLevel(Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    NORMAL = "normal"


class ActionClass(Enum):
    URGENT_SAFETY = "urgent_safety"
    IMMEDIATE_REPAIR = "immediate_repair"
    SCHEDULE_REPAIR = "schedule_repair"
    MONITOR = "monitor"
    NO_ACTION = "no_action"


@dataclass
class InspectionResult:
    request_id: str
    timestamp: str
    defect_score: float
    confidence: float
    severity: SeverityLevel
    action_class: ActionClass
    heatmap_path: str
    anomaly_regions: list
    asset_type: Optional[str] = None
    location: Optional[str] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["severity"] = self.severity.value
        d["action_class"] = self.action_class.value
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


SEVERITY_THRESHOLDS = {
    SeverityLevel.CRITICAL: 80,
    SeverityLevel.HIGH: 60,
    SeverityLevel.MEDIUM: 40,
    SeverityLevel.LOW: 20,
}

ACTION_MAPPING = {
    SeverityLevel.CRITICAL: ActionClass.URGENT_SAFETY,
    SeverityLevel.HIGH: ActionClass.IMMEDIATE_REPAIR,
    SeverityLevel.MEDIUM: ActionClass.SCHEDULE_REPAIR,
    SeverityLevel.LOW: ActionClass.MONITOR,
    SeverityLevel.NORMAL: ActionClass.NO_ACTION,
}


class InspectionPredictor:
    """Run inference on a single image and produce an InspectionResult."""

    def __init__(
        self,
        model_path: str,
        model_type: str = "patchcore",
        device: Optional[str] = None,
        output_dir: str = "./outputs",
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.model = self._load_model(model_path, model_type)
        self.model.eval()
        self.model.to(self.device)
        self.transform = self._get_transforms()

    def _load_model(self, model_path: str, model_type: str):
        from anomalib.models import Padim, Patchcore

        if model_type in ("patchcore", "patchcore_lite"):
            return Patchcore.load_from_checkpoint(model_path)
        if model_type == "padim":
            return Padim.load_from_checkpoint(model_path)
        raise ValueError(f"Unknown model type: {model_type}")

    @staticmethod
    def _get_transforms():
        import albumentations as A
        from albumentations.pytorch import ToTensorV2

        return A.Compose([
            A.Resize(256, 256),
            A.CenterCrop(224, 224),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])

    def predict(
        self,
        image_path: str,
        asset_type: Optional[str] = None,
        location: Optional[str] = None,
    ) -> InspectionResult:
        request_id = str(uuid.uuid4())[:8]
        timestamp = datetime.utcnow().isoformat()

        image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        original_size = image.shape[:2]

        transformed = self.transform(image=image_rgb)
        input_tensor = transformed["image"].unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(input_tensor)

        anomaly_map = outputs["anomaly_map"].squeeze().cpu().numpy()
        pred_score = outputs["pred_score"].item()

        defect_score = _normalize_score(pred_score)
        severity = _classify_severity(defect_score)
        action_class = ACTION_MAPPING[severity]
        confidence = _calculate_confidence(anomaly_map, pred_score)

        heatmap_path = _generate_heatmap(
            original_image=image,
            anomaly_map=anomaly_map,
            request_id=request_id,
            output_dir=self.output_dir,
        )

        anomaly_regions = _find_anomaly_regions(anomaly_map, original_size)

        return InspectionResult(
            request_id=request_id,
            timestamp=timestamp,
            defect_score=defect_score,
            confidence=confidence,
            severity=severity,
            action_class=action_class,
            heatmap_path=str(heatmap_path),
            anomaly_regions=anomaly_regions,
            asset_type=asset_type,
            location=location,
        )


class BatchInspectionProcessor:
    """Process a directory of images."""

    def __init__(self, predictor: InspectionPredictor):
        self.predictor = predictor

    def process_directory(
        self, input_dir: str, asset_type: Optional[str] = None,
    ) -> list:
        input_path = Path(input_dir)
        extensions = {".jpg", ".jpeg", ".png", ".bmp"}
        image_files = [f for f in input_path.iterdir() if f.suffix.lower() in extensions]
        results = []

        for image_file in image_files:
            try:
                result = self.predictor.predict(str(image_file), asset_type=asset_type)
                results.append(result)
            except Exception as exc:
                print(f"Error processing {image_file.name}: {exc}")

        return results


# --- Helper functions ---

def _normalize_score(raw_score: float) -> float:
    normalized = 100.0 / (1.0 + np.exp(-10.0 * (raw_score - 0.5)))
    return round(float(normalized), 2)


def _classify_severity(score: float) -> SeverityLevel:
    for level in (SeverityLevel.CRITICAL, SeverityLevel.HIGH, SeverityLevel.MEDIUM, SeverityLevel.LOW):
        if score >= SEVERITY_THRESHOLDS[level]:
            return level
    return SeverityLevel.NORMAL


def _calculate_confidence(anomaly_map: np.ndarray, pred_score: float) -> float:
    variance = np.var(anomaly_map)
    score_clarity = abs(pred_score - 0.5) * 2.0
    confidence = (score_clarity * 0.7 + min(variance, 1.0) * 0.3) * 100
    return round(float(confidence), 2)


def _generate_heatmap(
    original_image: np.ndarray,
    anomaly_map: np.ndarray,
    request_id: str,
    output_dir: Path,
) -> Path:
    h, w = original_image.shape[:2]
    resized = cv2.resize(anomaly_map, (w, h))
    normalized = (resized - resized.min()) / (resized.max() - resized.min() + 1e-8)
    uint8_map = (normalized * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(uint8_map, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(original_image, 0.6, heatmap, 0.4, 0)
    output_path = output_dir / f"heatmap_{request_id}.png"
    cv2.imwrite(str(output_path), overlay)
    return output_path


def _find_anomaly_regions(
    anomaly_map: np.ndarray,
    original_size: Tuple[int, int],
    threshold_percentile: float = 90,
) -> list:
    threshold = np.percentile(anomaly_map, threshold_percentile)
    binary_mask = (anomaly_map > threshold).astype(np.uint8)
    h, w = original_size
    binary_resized = cv2.resize(binary_mask, (w, h))
    contours, _ = cv2.findContours(binary_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    regions = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 100:
            x, y, bw, bh = cv2.boundingRect(contour)
            regions.append({"x": int(x), "y": int(y), "width": int(bw), "height": int(bh), "area": int(area)})
    return regions
