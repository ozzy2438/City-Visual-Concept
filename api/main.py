"""FastAPI inference service for Visual Inspection Copilot."""

import logging
import os
import tempfile
import time
from datetime import datetime
from typing import List, Optional

import requests as http_requests
import uvicorn
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Visual Inspection Copilot API",
    description="Industrial anomaly detection for FM operations",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global predictor — loaded at startup
predictor = None


@app.on_event("startup")
async def load_model():
    global predictor
    model_path = os.environ.get("MODEL_PATH", "./models/patchcore_best.ckpt")
    model_type = os.environ.get("MODEL_TYPE", "patchcore")
    logger.info("Loading model: %s (%s)", model_path, model_type)
    try:
        from src.inference.predictor import InspectionPredictor
        predictor = InspectionPredictor(model_path=model_path, model_type=model_type)
        logger.info("Model loaded successfully")
    except Exception as exc:
        logger.warning("Could not load model at startup: %s", exc)


# ── Request / Response schemas ──────────────────────────────────────

class PredictionRequest(BaseModel):
    image_url: str = Field(..., description="URL of the image to analyze")
    asset_type: Optional[str] = Field(None, description="Asset type (e.g. HVAC, pipe)")
    location: Optional[str] = Field(None, description="Location identifier")
    request_metadata: Optional[dict] = Field(None, description="Extra metadata")


class AnomalyRegion(BaseModel):
    x: int
    y: int
    width: int
    height: int
    area: int


class PredictionResponse(BaseModel):
    request_id: str
    timestamp: str
    defect_score: float = Field(..., ge=0, le=100)
    confidence: float = Field(..., ge=0, le=100)
    severity: str
    action_class: str
    heatmap_url: Optional[str] = None
    anomaly_regions: List[AnomalyRegion] = Field(default_factory=list)
    asset_type: Optional[str] = None
    location: Optional[str] = None
    processing_time_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    timestamp: str


# ── Endpoints ───────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy",
        model_loaded=predictor is not None,
        timestamp=datetime.utcnow().isoformat(),
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start = time.time()

    try:
        resp = http_requests.get(request.image_url, timeout=30)
        resp.raise_for_status()
    except http_requests.RequestException as exc:
        raise HTTPException(status_code=400, detail=f"Image download failed: {exc}")

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp.write(resp.content)
        tmp_path = tmp.name

    try:
        result = predictor.predict(
            image_path=tmp_path,
            asset_type=request.asset_type,
            location=request.location,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")
    finally:
        os.unlink(tmp_path)

    elapsed_ms = (time.time() - start) * 1000

    return PredictionResponse(
        request_id=result.request_id,
        timestamp=result.timestamp,
        defect_score=result.defect_score,
        confidence=result.confidence,
        severity=result.severity.value,
        action_class=result.action_class.value,
        heatmap_url=result.heatmap_path,
        anomaly_regions=[AnomalyRegion(**r) for r in result.anomaly_regions],
        asset_type=result.asset_type,
        location=result.location,
        processing_time_ms=round(elapsed_ms, 2),
    )


@app.post("/batch-predict")
async def batch_predict(requests_list: List[PredictionRequest], background_tasks: BackgroundTasks):
    batch_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    background_tasks.add_task(_process_batch, batch_id, requests_list)
    return {
        "batch_id": batch_id,
        "status": "processing",
        "total_images": len(requests_list),
    }


async def _process_batch(batch_id: str, items: List[PredictionRequest]):
    logger.info("Batch %s: processing %d images", batch_id, len(items))
    for i, req in enumerate(items):
        try:
            # Each item would be processed and stored in Cosmos DB
            logger.info("Batch %s: processed %d/%d", batch_id, i + 1, len(items))
        except Exception as exc:
            logger.error("Batch %s item %d failed: %s", batch_id, i, exc)


if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
