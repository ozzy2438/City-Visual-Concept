# Visual Inspection Copilot

Industrial anomaly detection for Facility Management (FM) operations. Technicians upload field photos and receive defect scores, explainable heatmaps, and recommended actions.

## Architecture

```
Technician App  →  Azure Blob Storage  →  Azure Functions (trigger)
                                              ↓
                                        Service Bus Queue
                                              ↓
                                   Container Apps (FastAPI + PatchCore)
                                              ↓
                                        Cosmos DB (results)  →  Power BI Dashboard
```

## Key Features

- **Anomaly Detection** — PatchCore / PaDiM via Anomalib (self-supervised, no defect labels needed)
- **Explainable Heatmaps** — pixel-level anomaly map overlaid on the original image
- **Severity & Action Classification** — critical / high / medium / low / normal → urgent_safety / immediate_repair / schedule_repair / monitor / no_action
- **Work Order Integration** — each result includes `request_id`, `severity`, `confidence`, `asset_type`, and evidence image
- **Azure-native** — Blob Storage, Functions, Container Apps, Cosmos DB, Key Vault, ACR
- **MLOps** — Azure ML training pipeline, model registry, CI/CD via GitHub Actions

## Project Structure

```
├── api/                    # FastAPI inference service
├── configs/                # Model config, Power BI queries, DAX measures
├── docker/                 # Dockerfile, docker-compose
├── functions/              # Azure Functions (blob trigger, queue trigger)
├── infrastructure/         # Terraform IaC
├── mlops/                  # Azure ML pipeline, model registry
├── notebooks/              # EDA and evaluation notebooks
├── src/
│   ├── data/               # Dataset management, augmentation
│   ├── inference/          # Predictor, heatmap generation
│   ├── models/             # Anomaly detector (PatchCore/PaDiM)
│   └── utils/              # EXIF stripping, helpers
└── tests/                  # Unit tests
```

## Datasets

| Dataset | Purpose | URL |
|---------|---------|-----|
| MVTec AD | Industrial anomaly detection (15 categories, pixel-level GT) | https://www.mvtec.com/company/research/datasets/mvtec-ad |
| SDNET2018 | Concrete crack detection (deck, pavement, wall) | https://digitalcommons.usu.edu/all_datasets/48/ |

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Download datasets (manual — see instructions)
python -m src.data.dataset_manager

# Train on a MVTec category
python -c "
from src.models.anomaly_detector import InspectionAnomalyDetector
detector = InspectionAnomalyDetector('patchcore')
dm = detector.prepare_mvtec_datamodule('bottle')
detector.train(dm)
"

# Run API locally
uvicorn api.main:app --reload

# Run with Docker
docker compose -f docker/docker-compose.yml up
```

## Evaluation Metrics

- **Image-level AUROC** — binary anomaly detection performance
- **Pixel-level AUROC** — localization accuracy (MVTec ground truth masks)
- **Crack classification accuracy** — SDNET2018 binary classification

## Infrastructure

```bash
cd infrastructure/terraform
terraform init
terraform plan
terraform apply
```

## License

Private — City FM internal use.
