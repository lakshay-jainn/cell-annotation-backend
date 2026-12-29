#!/usr/bin/env python3
"""
Background processor for handling model processing tasks.
This runs as a separate process to avoid blocking the admin interface.
"""

import sys
import os
import logging
import signal
import atexit
import tempfile

# Add the current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import db at module level
from db.models import db

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(tempfile.gettempdir(), 'background_processor.log')),  # Log to file in production
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Graceful shutdown handling
def signal_handler(signum, frame):
    logger.info(f"Received signal {signum}, shutting down gracefully")
    sys.exit(0)

signal.signal(signal.SIGTERM, signal_handler)
signal.signal(signal.SIGINT, signal_handler)

def create_job_app():
    """
    Minimal app: just the database. Jobs must not import server.py, which loads
    the whole web app and its image libraries into memory a second time.
    """
    from flask import Flask
    app = Flask(__name__)
    app.config["SQLALCHEMY_DATABASE_URI"] = os.environ.get("SQL_URI", "sqlite:///test.db")
    app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {"pool_pre_ping": True, "pool_recycle": 300}
    db.init_app(app)
    return app

def process_sample(sample_id):
    """Process a single sample that the admin page has already claimed."""
    try:
        logger.info(f"Starting background processing for sample: {sample_id}")

        app = create_job_app()
        
        with app.app_context():
            from worker_manual import process_sample_manually
            result = process_sample_manually(sample_id, claimed=True)

        if result['success']:
            logger.info(f"Sample {sample_id} processed successfully")
        else:
            logger.error(f"Sample {sample_id} processing failed: {result.get('error', 'Unknown error')}")
        return result['success']

    except Exception as e:
        logger.error(f"Background processing failed for {sample_id}: {e}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        try:
            from worker_manual import finish_sample
            finish_sample(sample_id, 'failed', message_done=False)
        except Exception as db_error:
            logger.error(f"Failed to update sample status: {db_error}")
        return False

def process_sqs_messages(max_messages=1):
    """Process SQS messages in the background."""
    try:
        logger.info(f"Starting background SQS processing (max {max_messages} messages)")

        app = create_job_app()
        
        with app.app_context():
            # Import here to avoid circular imports
            from sqs_processor import process_sqs_messages

            result = process_sqs_messages(max_messages)

            processed = result.get('processed', 0)
            errors = result.get('errors', 0)

            logger.info(f"SQS processing completed: {processed} processed, {errors} errors")
            return True

    except Exception as e:
        logger.error(f"Background SQS processing failed: {e}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        return False

def main():
    """Main entry point for background processing."""
    if len(sys.argv) < 2:
        logger.error("Usage: python background_processor.py <task_type> [args...]")
        sys.exit(1)

    task_type = sys.argv[1]

    if task_type == 'sample' and len(sys.argv) >= 3:
        sample_id = sys.argv[2]
        success = process_sample(sample_id)
        sys.exit(0 if success else 1)

    elif task_type == 'sqs':
        max_messages = int(sys.argv[2]) if len(sys.argv) >= 3 else 1
        success = process_sqs_messages(max_messages)
        sys.exit(0 if success else 1)

    elif task_type == 'cleanup':
        reset_count = cleanup_stuck_processing_samples()
        print(f"Reset {reset_count} stuck processing samples")
        sys.exit(0)

    else:
        logger.error(f"Unknown task type: {task_type}")
        logger.error("Supported task types: 'sample <sample_id>', 'sqs [max_messages]', or 'cleanup'")
        sys.exit(1)

def cleanup_stuck_processing_samples():
    """Reset samples stuck in 'processing' back to 'pending'."""
    from worker_manual import reset_stuck_samples
    return reset_stuck_samples()

if __name__ == '__main__':
    main()