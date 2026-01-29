"""Azure Function: Service Bus queue trigger — runs inference on queued images."""

import json
import logging
import os
from datetime import datetime, timedelta

import azure.functions as func
import requests
from azure.cosmos import CosmosClient
from azure.storage.blob import BlobServiceClient, BlobSasPermissions, generate_blob_sas


def main(msg: func.ServiceBusMessage):
    body = msg.get_body().decode("utf-8")
    request_data = json.loads(body)
    logging.info("Processing: %s", request_data["blob_name"])

    blob_url = _get_blob_url(request_data["blob_path"])
    result = _call_inference_api(blob_url, request_data)
    _save_to_cosmos(result)

    logging.info(
        "Done: score=%.1f severity=%s",
        result["defect_score"],
        result["severity"],
    )


def _get_blob_url(blob_path: str) -> str:
    conn_str = os.environ["AZURE_STORAGE_CONNECTION_STRING"]
    blob_service = BlobServiceClient.from_connection_string(conn_str)
    parts = blob_path.split("/")
    container_name, blob_name = parts[0], "/".join(parts[1:])
    blob_client = blob_service.get_blob_client(container_name, blob_name)

    sas = generate_blob_sas(
        account_name=blob_service.account_name,
        container_name=container_name,
        blob_name=blob_name,
        account_key=os.environ.get("AZURE_STORAGE_KEY"),
        permission=BlobSasPermissions(read=True),
        expiry=datetime.utcnow() + timedelta(hours=1),
    )
    return f"{blob_client.url}?{sas}"


def _call_inference_api(blob_url: str, metadata: dict) -> dict:
    api_url = os.environ["INFERENCE_API_URL"]
    payload = {
        "image_url": blob_url,
        "asset_type": metadata.get("asset_type"),
        "location": metadata.get("location"),
        "request_metadata": metadata,
    }
    resp = requests.post(f"{api_url}/predict", json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()


def _save_to_cosmos(result: dict):
    conn_str = os.environ["COSMOS_DB_CONNECTION_STRING"]
    client = CosmosClient.from_connection_string(conn_str)
    db = client.get_database_client("inspection-db")
    container = db.get_container_client("inspection-results")

    doc = {
        "id": result["request_id"],
        "timestamp": result["timestamp"],
        "defect_score": result["defect_score"],
        "confidence": result["confidence"],
        "severity": result["severity"],
        "action_class": result["action_class"],
        "heatmap_path": result.get("heatmap_url", ""),
        "anomaly_regions": result.get("anomaly_regions", []),
        "asset_type": result.get("asset_type", "unknown"),
        "location": result.get("location"),
        "ttl": 60 * 60 * 24 * 365,
    }
    container.create_item(doc)
