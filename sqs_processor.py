# sqs_processor.py
"""
Simple SQS message processor without continuous polling.
"""

import json
import logging
import os
import boto3
from worker_manual import process_sample_manually

logger = logging.getLogger(__name__)

# How long a received message stays hidden while its job runs. If the job crashes, the
# message comes back after this. Keep it longer than the slowest single job.
MESSAGE_HIDDEN_SECONDS = 600

def get_sqs_client():
    """Get SQS client.

    Credentials are resolved by the default boto3 chain, which picks up the
    EC2 instance profile / ECS task role in deployed environments. Do not pass
    aws_access_key_id/aws_secret_access_key here: explicit args take priority
    over the attached role and will break auth if they are stale or unset.
    """
    return boto3.client(
        'sqs',
        region_name=os.environ.get('AWS_REGION', 'us-east-1'),
        # endpoint_url=os.environ.get('AWS_ENDPOINT_URL', 'http://localstack:4566')
    )

def ensure_sqs_queue():
    """
    Ensure SQS queue exists, create it if it doesn't.
    
    Returns:
        str: Queue URL if successful, None if failed
    """
    sqs = get_sqs_client()
    queue_name = os.environ.get('SQS_QUEUE_NAME', 'my-queue')
    queue_url_env = os.environ.get('SQS_QUEUE_URL')
    
    # If queue URL is explicitly set, try to use it
    if queue_url_env:
        try:
            # Check if queue exists by getting its attributes
            sqs.get_queue_attributes(QueueUrl=queue_url_env, AttributeNames=['QueueArn'])
            logger.info(f"SQS queue exists: {queue_url_env}")
            return queue_url_env
        except sqs.exceptions.QueueDoesNotExist:
            logger.warning(f"SQS queue does not exist at URL: {queue_url_env}")
        except Exception as e:
            logger.error(f"Error checking queue at URL {queue_url_env}: {e}")
    
    # Try to create queue or get existing one
    try:
        # First, try to get queue URL by name (works if queue exists)
        response = sqs.get_queue_url(QueueName=queue_name)
        queue_url = response['QueueUrl']
        logger.info(f"SQS queue exists: {queue_url}")
        return queue_url
    except sqs.exceptions.QueueDoesNotExist:
        # Queue doesn't exist, create it
        try:
            # Create queue with minimal attributes for LocalStack compatibility
            response = sqs.create_queue(QueueName=queue_name)
            queue_url = response['QueueUrl']
            logger.info(f"Created SQS queue: {queue_url}")
            return queue_url
        except Exception as e:
            logger.error(f"Failed to create SQS queue {queue_name}: {e}")
            return None
    except Exception as e:
        logger.error(f"Error getting queue URL for {queue_name}: {e}")
        return None

def get_queue_url():
    """
    Get the SQS queue URL, ensuring the queue exists.
    Handles both Docker (localstack hostname) and host (localhost) contexts.
    
    Returns:
        str: Queue URL or None if failed
    """
    queue_url = ensure_sqs_queue()
    if queue_url:
        return queue_url
    else:
        # Fallback: use localhost for host machine access
        return 'http://localhost:4566/000000000000/my-queue'

def get_queue_status():
    """
    Get the current status of the SQS queue.
    
    Returns:
        dict: Queue status information
    """
    try:
        sqs = get_sqs_client()
        queue_url = get_queue_url()
        
        if not queue_url:
            return {
                'success': False,
                'error': 'Could not get or create SQS queue',
                'messages_available': 0,
                'messages_in_flight': 0,
                'total_messages': 0
            }
        
        # Get queue attributes
        response = sqs.get_queue_attributes(
            QueueUrl=queue_url,
            AttributeNames=['ApproximateNumberOfMessages', 'ApproximateNumberOfMessagesNotVisible']
        )
        
        attributes = response.get('Attributes', {})
        
        return {
            'success': True,
            'queue_url': queue_url,
            'messages_available': int(attributes.get('ApproximateNumberOfMessages', 0)),
            'messages_in_flight': int(attributes.get('ApproximateNumberOfMessagesNotVisible', 0)),
            'total_messages': int(attributes.get('ApproximateNumberOfMessages', 0)) + 
                            int(attributes.get('ApproximateNumberOfMessagesNotVisible', 0))
        }
        
    except Exception as e:
        logger.error(f"Error getting queue status: {e}")
        return {
            'success': False,
            'error': str(e),
            'messages_available': 0,
            'messages_in_flight': 0,
            'total_messages': 0
        }

def process_sqs_messages(max_messages=1, process_all=True):
    """
    Process messages from SQS queue on-demand (not continuous polling).

    Takes a small batch, finishes it, then takes the next, so messages that are still
    waiting stay in the queue.
    
    Args:
        max_messages (int): Messages to take at a time (1-10)
        process_all (bool): If True, keep going until the queue is empty
    """
    counts = {'processed': 0, 'errors': 0, 'skipped': 0, 'total_messages': 0}
    kept_ids = set()  # left for a later run, so this run does not retry them
    
    try:
        sqs = get_sqs_client()
        queue_url = get_queue_url()
        logger.info(f"Processing SQS messages from queue: {queue_url}")
        
        while True:
            response = sqs.receive_message(
                QueueUrl=queue_url,
                MaxNumberOfMessages=max_messages,
                WaitTimeSeconds=5,  # Without a wait, SQS can answer "empty" when it is not
                MessageAttributeNames=['All'],
                VisibilityTimeout=MESSAGE_HIDDEN_SECONDS * max_messages
            )
            messages = response.get('Messages', [])
            if not messages:
                break
            
            for message in messages:
                if message['MessageId'] in kept_ids:
                    continue
                counts['total_messages'] += 1
                outcome, done = _process_message(message)
                counts[outcome] += 1
                if done:
                    sqs.delete_message(QueueUrl=queue_url, ReceiptHandle=message['ReceiptHandle'])
                else:
                    kept_ids.add(message['MessageId'])
                logger.info(f"Message {counts['total_messages']}: {outcome}, {'deleted' if done else 'kept for a later run'}")
            
            if not process_all:
                break
        
        summary = f"Processed {counts['processed']} messages, {counts['errors']} errors, {counts['skipped']} skipped"
        logger.info(f"SQS processing complete: {summary}")
        return {'success': True, 'message': summary, **counts}
        
    except Exception as e:
        logger.exception("Error in SQS message processing")
        return {'success': False, 'error': str(e), **counts}

def _process_message(message):
    """
    Process one received message.
    
    Returns:
        tuple: 'processed', 'errors' or 'skipped', and whether the message can be deleted
    """
    try:
        message_data = json.loads(message['Body'])
    except json.JSONDecodeError:
        logger.warning(f"Non-JSON message received: {message['Body'][:100]}")
        return 'errors', True
    
    # The job ID alone says which sample this is; everything else about the sample is read
    # from the database. Never guess from other fields: a wrong guess would give one
    # patient's sample another job's result.
    job_id = message_data.get('jobId') if isinstance(message_data, dict) else None
    if not job_id or not isinstance(job_id, str):
        logger.warning(f"Message without a valid jobId: {message['Body'][:100]}")
        return 'errors', True
    
    # Claims the sample first, so a duplicate message is skipped
    result = process_sample_manually(job_id)
    if result['success']:
        return 'processed', True
    if not result.get('skipped'):
        logger.error(f"Sample {job_id} was not processed: {result['error']}")
    return 'skipped' if result.get('skipped') else 'errors', bool(result.get('permanent'))
