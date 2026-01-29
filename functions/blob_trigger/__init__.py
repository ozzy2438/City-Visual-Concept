"""Azure Function: Blob trigger — fires when a new photo is uploaded."""

import json
import logging
import os
from datetime import datetime

import azure.functions as func
from azure.servicebus import ServiceBusClient, ServiceBusMessage


def main(myblob: func.InputStream):
    logging.info("New image uploaded: %s (%d bytes)", myblob.name, myblob.length)

    blob_name = myblob.name.split("/")[-1]
    metadata = {
        "blob_name": blob_name,
        "blob_path": myblob.name,
        "upload_time": datetime.utcnow().isoformat(),
        "size_bytes": myblob.length,
    }

    _send_to_inference_queue(metadata)
    logging.info("Queued for inference: %s", blob_name)


def _send_to_inference_queue(metadata: dict):
    conn_str = os.environ["SERVICE_BUS_CONNECTION_STRING"]
    with ServiceBusClient.from_connection_string(conn_str) as client:
        with client.get_queue_sender("inference-queue") as sender:
            msg = ServiceBusMessage(
                json.dumps(metadata),
                content_type="application/json",
                subject="inspection-request",
            )
            sender.send_messages(msg)
