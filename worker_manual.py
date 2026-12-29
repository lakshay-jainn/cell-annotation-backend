# worker_manual.py - Manual processing utilities
"""
Model processing utilities for manual admin control.
This replaces the automated SQS polling with manual trigger functions.
"""

import os
import logging
import requests
import boto3
import tempfile
from datetime import datetime, timedelta
from botocore.config import Config
from botocore.exceptions import ClientError
from db.models import Sample
from sqlalchemy import and_, create_engine, or_
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("worker_manual")

# Environment variables
REGION = os.environ.get("AWS_REGION", "us-east-1")
ENDPOINT = os.environ.get("AWS_ENDPOINT_URL")
S3_BUCKET_NAME = os.environ.get("S3_BUCKET_NAME")
MODEL_API_URL = os.environ.get("MODEL_API_URL")
HF_API_KEY = os.environ.get("HF_API_KEY")
# A sample still 'processing' after this long is treated as stuck, and another job may
# take it over. Keep it longer than the slowest single job.
STUCK_AFTER_MINUTES = int(os.environ.get("STUCK_AFTER_MINUTES", "15"))

boto_conf = Config(retries={"max_attempts": 4, "mode": "standard"})

# Initialize AWS clients
if ENDPOINT:
    s3 = boto3.client("s3", region_name=REGION, endpoint_url=ENDPOINT, config=boto_conf)
else:
    s3 = boto3.client("s3", region_name=REGION, config=boto_conf)

# Database setup
SQL_URI = os.getenv("SQL_URI")
engine = create_engine(
    SQL_URI,
    pool_size=5,
    max_overflow=10,
    pool_pre_ping=True,
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

def download_from_s3(bucket, key, local_path):
    """Download file from S3 to local path."""
    log.info("Downloading file %s/%s to %s", bucket, key, local_path)
    try:
        s3.download_file(bucket, key, local_path)
        log.info("Download successful.")
    except Exception as e:
        log.error("Failed to download file from S3. Error: %s", e)
        raise

def upload_to_s3(bucket, local_path, key):
    """Upload file from local path to S3."""
    log.info("Uploading file %s to %s/%s", local_path, bucket, key)
    try:
        s3.upload_file(local_path, bucket, key)
        log.info("Upload successful.")
    except Exception as e:
        log.error("Failed to upload file to S3. Error: %s", e)
        raise

def call_model_api(local_image_path):
    """
    Call the model API with an image file.
    Returns the CSV content.
    """
    log.info("Sending image to model API at %s", MODEL_API_URL)
    
    if not MODEL_API_URL:
        raise ValueError("MODEL_API_URL environment variable not set")
    
    try:
        with open(local_image_path, 'rb') as img_file:
            files = {"image": img_file}
            headers = {"Authorization": f"Bearer {HF_API_KEY}"} if HF_API_KEY else {}
            
            response = requests.post(MODEL_API_URL, files=files, headers=headers, timeout=180)
            response.raise_for_status()
            
            log.info("Model API call successful. Received %d bytes.", len(response.content))
            return response.content
            
    except requests.exceptions.RequestException as e:
        log.error("Model API call failed. Error: %s", e)
        raise

def claim_sample(sample_id):
    """
    Mark a sample 'processing' if it is free to process. This is one database update,
    so when several jobs try at once only one of them wins.

    Returns:
        str: 'claimed', 'completed' (already has a result), 'processing' (another job
        has it) or 'missing'
    """
    now = datetime.utcnow()
    cutoff = now - timedelta(minutes=STUCK_AFTER_MINUTES)
    with SessionLocal() as session:
        claimed = session.query(Sample).filter(
            Sample.job_id == sample_id,
            or_(
                Sample.inference_status.notin_(['processing', 'completed']),
                and_(Sample.inference_status == 'processing', Sample.updated_at < cutoff)
            )
        ).update(
            {'inference_status': 'processing', 'updated_at': now},
            synchronize_session=False
        )
        session.commit()
        if claimed:
            return 'claimed'
        status = session.query(Sample.inference_status).filter_by(job_id=sample_id).scalar()
    if status is None:
        return 'missing'
    # Any other status means it changed just now, so treat it as taken
    return 'completed' if status == 'completed' else 'processing'

def finish_sample(sample_id, status, s3_inference_key=None, message_done=True):
    """
    Save a job's outcome in its own short session.
    Tries once more if the database connection was dropped.

    Args:
        status: 'completed' or 'failed'. 'failed' never replaces 'completed', in case
            another job took over and finished first.
        message_done: False if the queue message is kept for a retry
    """
    values = {'inference_status': status, 'updated_at': datetime.utcnow()}
    if s3_inference_key:
        values['s3_inference_key'] = s3_inference_key
    if message_done:
        values['queued_at'] = None
    for attempt in (1, 2):
        try:
            with SessionLocal() as session:
                query = session.query(Sample).filter(Sample.job_id == sample_id)
                if status != 'completed':
                    query = query.filter(Sample.inference_status != 'completed')
                query.update(values, synchronize_session=False)
                session.commit()
                return
        except OperationalError as e:
            if attempt == 2:
                raise
            log.warning(f"Database connection failed while saving sample {sample_id}, retrying: {e}")

def reset_stuck_samples(older_than_minutes=STUCK_AFTER_MINUTES):
    """
    Set samples that have been 'processing' for too long back to 'pending'.

    Returns:
        int: Number of samples reset
    """
    now = datetime.utcnow()
    cutoff = now - timedelta(minutes=older_than_minutes)
    with SessionLocal() as session:
        count = session.query(Sample).filter(
            Sample.inference_status == 'processing',
            or_(Sample.updated_at.is_(None), Sample.updated_at < cutoff)
        ).update(
            {'inference_status': 'pending', 'updated_at': now},
            synchronize_session=False
        )
        session.commit()
    return count

def _is_missing_object(exc):
    """True if S3 said the object does not exist, so a retry cannot succeed."""
    return (
        isinstance(exc, ClientError)
        and exc.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound")
    )

def process_sample_manually(sample_id, claimed=False):
    """
    Process a single sample (called from the admin interface and the SQS run).
    A sample that is already completed, or that another job is processing, is skipped.

    No database session is open during the S3 and model calls: the database
    closes connections that sit idle.
    
    Args:
        sample_id (str): Job ID (primary key) of the sample to process
        claimed (bool): True if the caller has already claimed the sample
        
    Returns:
        dict: Result with 'success'. Otherwise it also has 'error', 'permanent' (the
        queue message is of no more use) and, for a duplicate, 'skipped'.
    """
    temp_image_path = None
    temp_csv_path = None
    
    try:
        if not claimed:
            outcome = claim_sample(sample_id)
            if outcome == 'missing':
                return {"success": False, "permanent": True, "error": f"Sample {sample_id} not found"}
            if outcome != 'claimed':
                log.info(f"Skipping sample {sample_id}: already {outcome}")
                return {
                    "success": False,
                    "skipped": True,
                    # Keep the message of a job in progress, in case that job crashes
                    "permanent": outcome == 'completed',
                    "error": f"Sample {sample_id} is already {outcome}"
                }
            claimed = True
        
        with SessionLocal() as session:
            s3_key = session.query(Sample.s3_object_key).filter_by(job_id=sample_id).scalar()
        
        if not s3_key:
            finish_sample(sample_id, 'failed')
            return {"success": False, "permanent": True, "error": f"Sample {sample_id} has no S3 object key"}
        
        log.info(f"Starting manual processing of sample {sample_id}")
        
        # Download image from S3 to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as temp_img:
            temp_image_path = temp_img.name
        
        download_from_s3(S3_BUCKET_NAME, s3_key, temp_image_path)
        
        # Call model API
        csv_content = call_model_api(temp_image_path)
        
        # Save CSV content to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as temp_csv:
            temp_csv_path = temp_csv.name
            temp_csv.write(csv_content)
        
        # Upload CSV result to S3
        csv_key = f"{os.path.dirname(s3_key)}/results.csv"
        upload_to_s3(S3_BUCKET_NAME, temp_csv_path, csv_key)
        
        finish_sample(sample_id, 'completed', csv_key)
        
        log.info(f"Successfully processed sample {sample_id}")
        return {
            "success": True, 
            "message": f"Sample {sample_id} processed successfully",
            "inference_key": csv_key
        }
        
    except Exception as e:
        log.error(f"Error in manual processing of sample {sample_id}: {e}")
        permanent = _is_missing_object(e)
        
        # A sample this job never claimed keeps its status
        if claimed:
            try:
                finish_sample(sample_id, 'failed', message_done=permanent)
            except Exception as db_error:
                log.error(f"Failed to update sample status to failed: {db_error}")
        
        return {"success": False, "permanent": permanent, "error": str(e)}
        
    finally:
        # Clean up temporary files
        if temp_image_path and os.path.exists(temp_image_path):
            os.remove(temp_image_path)
            log.info("Deleted temporary image file.")
        if temp_csv_path and os.path.exists(temp_csv_path):
            os.remove(temp_csv_path)
            log.info("Deleted temporary CSV file.")

def process_all_pending_samples():
    """
    Process all pending samples manually.
    
    Returns:
        dict: Processing results summary
    """
    try:
        log.info("Starting process_all_pending_samples function")
        with SessionLocal() as session:
            pending_samples = session.query(Sample).filter(
                Sample.inference_status.in_(['pending', 'failed'])  # Process both pending and failed
            ).all()
            
            log.info(f"Found {len(pending_samples)} pending/failed samples")
            
            if not pending_samples:
                log.info("No pending samples to process")
                return {"success": True, "message": "No pending samples to process", "processed": 0, "failed": 0}
            
            log.info(f"Starting batch processing of {len(pending_samples)} samples")
            
            success_count = 0
            error_count = 0
            errors = []
            
            for sample in pending_samples:
                log.info(f"Processing sample {sample.job_id}")
                result = process_sample_manually(sample.job_id)
                log.info(f"Result for sample {sample.job_id}: {result}")
                if result["success"]:
                    success_count += 1
                else:
                    error_count += 1
                    errors.append(f"Sample {sample.job_id}: {result['error']}")
            
            log.info(f"Batch processing completed. Success: {success_count}, Errors: {error_count}")
            
            return {
                "success": True,
                "processed": success_count,
                "failed": error_count,
                "errors": errors[:10] if errors else []  # Limit to first 10 errors
            }
            
    except Exception as e:
        log.error(f"Error in batch processing: {e}")
        import traceback
        traceback.print_exc()
        return {"success": False, "error": str(e)}

def get_processing_status():
    """
    Get current processing status summary.
    
    Returns:
        dict: Status summary with counts
    """
    try:
        with SessionLocal() as session:
            pending_count = session.query(Sample).filter(
                Sample.inference_status == 'pending'
            ).count()
            
            processing_count = session.query(Sample).filter(
                Sample.inference_status == 'processing'
            ).count()
            
            completed_count = session.query(Sample).filter(
                Sample.inference_status == 'completed'
            ).count()
            
            failed_count = session.query(Sample).filter(
                Sample.inference_status == 'failed'
            ).count()
            
            return {
                "success": True,
                "pending": pending_count,
                "processing": processing_count,
                "completed": completed_count,
                "failed": failed_count,
                "total": pending_count + processing_count + completed_count + failed_count
            }
            
    except Exception as e:
        log.error(f"Error getting processing status: {e}")
        return {"success": False, "error": str(e)}

# Legacy function kept for compatibility - now does nothing
def poll_loop():
    """
    Legacy function - automatic polling has been disabled.
    Use process_sample_manually() or process_all_pending_samples() instead.
    """
    log.warning("Automatic polling has been disabled. Use manual processing through admin interface.")
    return

if __name__ == "__main__":
    # If run directly, show status instead of starting poll loop
    print("Worker converted to manual mode - automatic polling disabled")
    
    if not S3_BUCKET_NAME or not MODEL_API_URL:
        print("Error: S3_BUCKET_NAME or MODEL_API_URL environment variable is not set.")
        exit(1)
    
    status = get_processing_status()
    if status["success"]:
        print(f"Current status: {status['pending']} pending, {status['processing']} processing, {status['completed']} completed")
    else:
        print(f"Error getting status: {status['error']}")