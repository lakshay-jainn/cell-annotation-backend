# utilities/enqueue_utility.py
import os
import json
import boto3
import botocore
import logging
from datetime import datetime
from sqlalchemy import or_, update
from db.models import QUEUE_RETENTION, Sample, db
from sqs_processor import get_queue_url

log = logging.getLogger(__name__)

REGION = os.environ.get("AWS_REGION")
ENDPOINT = os.environ.get("AWS_ENDPOINT_URL")

if ENDPOINT:
    sqs = boto3.client("sqs", region_name=REGION)
else:
    sqs = boto3.client("sqs", region_name=REGION)

def _mark_queued(job_id):
    """
    Record that a sample is being queued. This is one database update, so when two
    requests queue the same sample only one of them wins.
    
    Returns:
        bool: False if it is already queued, processing, completed or missing
    """
    now = datetime.utcnow()
    result = db.session.execute(
        update(Sample).where(
            Sample.job_id == job_id,
            Sample.inference_status.notin_(['processing', 'completed']),
            or_(Sample.queued_at.is_(None), Sample.queued_at <= now - QUEUE_RETENTION)
        ).values(queued_at=now).execution_options(synchronize_session=False)
    )
    db.session.commit()
    return result.rowcount == 1

def _clear_queued(*conditions):
    """Forget the queue mark of the matching samples."""
    db.session.execute(
        update(Sample).where(Sample.queued_at.isnot(None), *conditions)
        .values(queued_at=None).execution_options(synchronize_session=False)
    )
    db.session.commit()

def _undo_mark(job_id):
    """The message was not sent, so the sample can be queued again."""
    if job_id:
        try:
            _clear_queued(Sample.job_id == job_id)
        except Exception:
            db.session.rollback()
            log.exception(f"Could not clear the queue mark of {job_id}")

def enqueue(payload):
    """
    Enqueue a sample to SQS, unless it is already queued, processing or completed.
    
    Args:
        payload: Dictionary containing job information (must include 'jobId')
    
    Returns:
        Dictionary with enqueue status and details
    """
    marked_job_id = None
    try:
        # 1. Validate the payload
        if not isinstance(payload, dict) or not payload.get('jobId'):
            raise ValueError("Payload must be a dictionary with a jobId.")

        queue_url = get_queue_url()
        if not queue_url:
            raise ValueError("Could not get or create SQS queue.")

        # 2. Skip duplicates
        job_id = payload['jobId']
        if not _mark_queued(job_id):
            log.info(f"Job {job_id} is already queued, processing or completed, skipping")
            return {
                "enqueued": False,
                "already_queued": True,
                "job_id": job_id,
                "message": "Sample is already queued, processing or completed"
            }
        marked_job_id = job_id

        # 3. Send the message to SQS
        resp = sqs.send_message(
            QueueUrl=queue_url,
            MessageBody=json.dumps(payload)
        )

        # 4. Return a successful result
        return {
            "enqueued": True,
            "already_queued": False,
            "message_id": resp.get("MessageId"),
            "queue_url": queue_url
        }

    except botocore.exceptions.ClientError as e:
        _undo_mark(marked_job_id)
        log.exception("AWS ClientError while enqueueing")
        return {
            "error": "aws_client_error",
            "details": e.response,
        }
    except ValueError as e:
        log.error(f"Validation error: {e}")
        return {
            "error": "validation_error",
            "details": str(e)
        }
    except Exception as e:
        _undo_mark(marked_job_id)
        log.exception("Unexpected error while enqueueing")
        return {
            "error": "internal_server_error",
            "details": str(e)
        }

def clear_queue():
    """
    Purge all messages from the SQS queue.
    Returns dict with success status and message count if available.
    """
    try:
        queue_url = get_queue_url()
        if not queue_url:
            raise ValueError("Could not get or create SQS queue.")

        # Purge the queue (deletes all messages)
        sqs.purge_queue(QueueUrl=queue_url)
        log.info(f"Successfully purged queue: {queue_url}")
        
        # Nothing is queued any more
        _clear_queued()
        
        return {
            "cleared": True,
            "queue_url": queue_url
        }

    except botocore.exceptions.ClientError as e:
        log.exception("AWS ClientError while clearing queue")
        return {
            "error": "aws_client_error",
            "details": e.response,
        }
    except ValueError as e:
        log.error(f"Validation error: {e}")
        return {
            "error": "validation_error",
            "details": str(e)
        }
    except Exception as e:
        log.exception("Unexpected error while clearing queue")
        return {
            "error": "internal_server_error",
            "details": str(e)
        }