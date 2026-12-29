"""
Regression tests for the defects in docs/defects/PSG_DEFECTS.md.

Run from the repository root:  python -m unittest discover tests
They use a temporary SQLite database and fake AWS clients: nothing is sent to AWS,
the model or the real database.

To use PostgreSQL instead, set TEST_SQL_URI to an empty database whose name contains
"psg_test". Its tables are dropped.
"""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from unittest import mock

TMP = tempfile.mkdtemp(prefix="psg-tests-")
SQL_URI = os.environ.get("TEST_SQL_URI") or "sqlite:///" + os.path.join(TMP, "test.db").replace("\\", "/")
assert SQL_URI.startswith("sqlite") or "psg_test" in SQL_URI, "refusing to use this database"
os.environ.update({
    "SQL_URI": SQL_URI,
    "SECRET_KEY": "test-only", "JWT_SECRET_KEY": "test-only",
    "S3_BUCKET_NAME": "test-bucket", "AWS_REGION": "us-east-1",
    "SQS_QUEUE_URL": "https://sqs.test/queue", "MODEL_API_URL": "https://model.test/infer",
    "ADMIN_EMAIL": "", "ADMIN_PASSWORD": "", "PYTHONIOENCODING": "utf-8",
})
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for stream in (sys.stdout, sys.stderr):
    stream.reconfigure(encoding="utf-8")

with mock.patch("boto3.client"):
    import server
    import sqs_processor
    import worker_manual
from botocore.exceptions import ClientError
from flask import g
from sqlalchemy import event
from sqlalchemy.exc import OperationalError
from db.models import Patient, PatientAnnotation, Sample, SampleAnnotation, User, UserRole, db
from utilities import aws_utility, enqueue_utility
from utilities.auth_utility import create_token, hash_password

app = server.app
app.config["TESTING"] = True
if getattr(server, "limiter", None):
    server.limiter.enabled = False
REAL_POPEN = subprocess.Popen


class FakeSQS:
    """A queue that hides a message once it has been received."""

    def __init__(self, job_ids=()):
        self.messages, self.hidden, self.receives = {}, set(), 0
        for job_id in job_ids:
            self.send_message(json.dumps({"jobId": job_id, "s3ObjectKey": f"up/{job_id}/x.jpg",
                                          "s3BucketName": "test-bucket", "status": "pending"}))

    def send_message(self, MessageBody, **_):
        message_id = str(len(self.messages))
        self.messages[message_id] = MessageBody
        return {"MessageId": message_id}

    def receive_message(self, MaxNumberOfMessages=1, **_):
        self.receives += 1
        ready = [m for m in self.messages if m not in self.hidden][:MaxNumberOfMessages]
        self.hidden.update(ready)
        return {"Messages": [{"Body": self.messages[m], "ReceiptHandle": m, "MessageId": m} for m in ready]}

    def delete_message(self, ReceiptHandle, **_):
        self.messages.pop(ReceiptHandle, None)

    def purge_queue(self, **_):
        self.messages.clear()

    def jobs(self):
        return [json.loads(body)["jobId"] for body in self.messages.values()]


class Base(unittest.TestCase):
    def setUp(self):
        ctx = app.app_context()
        ctx.push()
        self.addCleanup(ctx.pop)
        db.session.remove()
        db.drop_all()
        db.create_all()
        self.addCleanup(db.session.remove)
        self.s3 = self.patch(worker_manual, "s3", mock.MagicMock())

    def patch(self, target, name, new):
        patcher = mock.patch.object(target, name, new)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def add_samples(self, *job_ids, status="pending", age_minutes=0):
        when = datetime.utcnow() - timedelta(minutes=age_minutes)
        for job_id in job_ids:
            db.session.add(Sample(job_id=job_id, s3_object_key=f"up/{job_id}/x.jpg",
                                  inference_status=status, updated_at=when))
        db.session.commit()

    def status(self, job_id):
        db.session.remove()
        return db.session.get(Sample, job_id).inference_status

    def sample(self, job_id):
        db.session.remove()
        return db.session.get(Sample, job_id)

    def run_queue(self, job_ids, model):
        queue = self.queue = FakeSQS(job_ids)
        self.patch(sqs_processor, "get_sqs_client", lambda: queue)
        self.patch(sqs_processor, "get_queue_url", lambda: "https://sqs.test/queue")
        self.patch(worker_manual, "call_model_api", model)
        self.result = sqs_processor.process_sqs_messages(1)
        return queue

    def admin_client(self):
        db.session.add(User(name="A", email="admin@test", password=hash_password("pw"),
                            role=UserRole.ADMIN, hospital="NA", location="NA"))
        db.session.commit()
        client = app.test_client()
        client.post("/admin/login", data={"email": "admin@test", "password": "pw"})
        return client


class TestP1JobOutput(Base):
    def check(self, path, **request):
        started = []

        def popen_noisy_job(args, **kwargs):
            code = "import sys\nfor _ in range(4000): print('x' * 100); print('y' * 100, file=sys.stderr)"
            started.append(REAL_POPEN([sys.executable, "-c", code], **kwargs))
            return started[-1]

        client = self.admin_client()
        with mock.patch("subprocess.Popen", popen_noisy_job):
            client.post(path, **request)
        self.assertEqual(len(started), 1)
        try:
            self.assertEqual(started[0].wait(timeout=10), 0)
        except subprocess.TimeoutExpired:
            self.fail("the job froze writing its output")
        finally:
            started[0].kill()
            started[0].wait()

    def test_queue_run_does_not_freeze(self):
        self.check("/admin/modelprocessing/process-sqs")

    def test_single_sample_does_not_freeze(self):
        self.add_samples("a")
        self.check("/admin/modelprocessing/process-sample", data={"sample_id": "a"})


class TestP2Connections(Base):
    def test_no_connection_is_held_during_the_model_call(self):
        self.add_samples("a")
        held = []

        def model(_path):
            held.append((db.engine.pool.checkedout(), worker_manual.engine.pool.checkedout()))
            return b"csv"

        self.run_queue(["a"], model)
        self.assertEqual(held, [(0, 0)])
        self.assertEqual(self.status("a"), "completed")

    def drop_connection_once(self, when):
        dropped = []

        def drop_once(conn, cursor, statement, parameters, context, executemany):
            if statement.startswith("UPDATE") and when(str(parameters)) and not dropped:
                dropped.append(True)
                raise OperationalError(statement, parameters, Exception("SSL connection has been closed"))

        event.listen(worker_manual.engine, "before_cursor_execute", drop_once)
        self.addCleanup(event.remove, worker_manual.engine, "before_cursor_execute", drop_once)
        return dropped

    def test_a_connection_dropped_while_saving_is_retried(self):
        self.add_samples("a")
        dropped = self.drop_connection_once(lambda values: "results.csv" in values)
        self.run_queue(["a"], lambda _path: b"csv")
        self.assertTrue(dropped)
        self.assertEqual(self.status("a"), "completed")

    def test_a_connection_dropped_while_claiming_leaves_the_job_waiting(self):
        self.add_samples("a", "b")
        dropped = self.drop_connection_once(lambda values: True)
        queue = self.run_queue(["a", "b"], lambda _path: b"csv")
        self.assertTrue(dropped)
        self.assertEqual([self.status(j) for j in "ab"], ["pending", "completed"])
        self.assertEqual(queue.jobs(), ["a"])

    def test_flask_connections_are_checked_before_use(self):
        self.assertTrue(db.engine.pool._pre_ping)


class TestP3P4QueueRun(Base):
    def test_a_dropped_connection_does_not_fail_later_jobs(self):
        self.add_samples("a", "b", "c")
        calls = []

        def model(_path):
            calls.append(1)
            if len(calls) == 1:
                db.session.connection().invalidate()  # what a closed connection does
            return b"csv"

        queue = self.run_queue(["a", "b", "c"], model)
        self.assertEqual([self.status(j) for j in "abc"], ["completed"] * 3)
        self.assertEqual(queue.jobs(), [])

    def test_a_temporary_failure_keeps_its_message(self):
        self.add_samples("a", "b")
        outcomes = [RuntimeError("model down"), b"csv"]

        def model(_path):
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        queue = self.run_queue(["a", "b"], model)
        self.assertEqual(queue.jobs(), ["a"])
        self.assertEqual([self.status(j) for j in "ab"], ["failed", "completed"])
        self.assertEqual((self.result["processed"], self.result["errors"]), (1, 1))

    def test_a_failure_before_processing_leaves_the_sample_waiting(self):
        self.add_samples("a")
        self.patch(sqs_processor, "process_sample_manually", mock.Mock(side_effect=RuntimeError("boom")))
        queue = self.run_queue(["a"], None)
        self.assertEqual(self.status("a"), "pending")
        self.assertEqual(queue.jobs(), ["a"])

    def test_a_missing_image_is_failed_and_its_message_removed(self):
        self.add_samples("a")
        self.s3.download_file.side_effect = ClientError({"Error": {"Code": "404"}}, "HeadObject")
        queue = self.run_queue(["a"], None)
        self.assertEqual(self.status("a"), "failed")
        self.assertEqual(queue.jobs(), [])


class TestP5SmallBatches(Base):
    def test_waiting_messages_stay_in_the_queue(self):
        self.add_samples("a", "b", "c")
        seen = []

        def model(_path):
            seen.append((len(self.queue.hidden), [self.status(j) for j in "abc"]))
            return b"csv"

        self.run_queue(["a", "b", "c"], model)
        self.assertEqual(seen, [(1, ["processing", "pending", "pending"]),
                                (2, ["completed", "processing", "pending"]),
                                (3, ["completed", "completed", "processing"])])
        self.assertEqual(self.result["processed"], 3)


class TestP15Duplicates(Base):
    def setUp(self):
        super().setUp()
        self.model = mock.Mock(return_value=b"csv")

    def test_a_duplicate_message_is_processed_once(self):
        self.add_samples("a")
        queue = self.run_queue(["a", "a"], self.model)
        self.assertEqual(self.model.call_count, 1)
        self.assertEqual(self.status("a"), "completed")
        self.assertEqual(queue.jobs(), [])
        self.assertEqual((self.result["processed"], self.result["skipped"]), (1, 1))

    def test_a_completed_sample_is_never_hidden_or_overwritten(self):
        self.add_samples("a", status="completed")
        before = self.sample("a").updated_at
        queue = self.run_queue(["a"], self.model)
        self.model.assert_not_called()
        self.s3.upload_file.assert_not_called()
        self.assertEqual((self.status("a"), self.sample("a").updated_at), ("completed", before))
        self.assertEqual(queue.jobs(), [])

    def test_a_sample_in_progress_is_skipped_and_its_message_kept(self):
        self.add_samples("a", status="processing", age_minutes=1)
        queue = self.run_queue(["a"], self.model)
        self.model.assert_not_called()
        self.assertEqual((self.status("a"), queue.jobs()), ("processing", ["a"]))

    def test_a_stuck_sample_is_taken_over(self):
        self.add_samples("a", status="processing", age_minutes=600)
        self.run_queue(["a"], self.model)
        self.assertEqual(self.status("a"), "completed")

    def test_a_late_failure_does_not_replace_a_completed_result(self):
        self.add_samples("a", status="completed")
        worker_manual.finish_sample("a", "failed")
        self.assertEqual(self.status("a"), "completed")

    def test_only_one_of_many_jobs_claims_a_sample(self):
        for round_number in range(10):
            job_id = f"race-{round_number}"
            self.add_samples(job_id)
            with ThreadPoolExecutor(8) as pool:
                outcomes = list(pool.map(worker_manual.claim_sample, [job_id] * 8))
            self.assertEqual(sorted(outcomes), ["claimed"] + ["processing"] * 7)

    def test_process_button_does_not_restart_a_completed_sample(self):
        self.add_samples("a", status="completed")
        client = self.admin_client()
        with mock.patch("admin_views.start_background_job") as start:
            response = client.post("/admin/modelprocessing/process-sample", json={"sample_id": "a"})
        start.assert_not_called()
        self.assertEqual(response.get_json()["status"], "error")
        self.assertEqual(self.status("a"), "completed")

    def test_process_button_job_runs_the_claimed_sample(self):
        self.add_samples("a")
        client = self.admin_client()
        with mock.patch("admin_views.start_background_job") as start:
            start.return_value.pid = 1
            client.post("/admin/modelprocessing/process-sample", json={"sample_id": "a"})
        start.assert_called_once_with("sample", "a")
        self.assertEqual(self.status("a"), "processing")
        self.patch(worker_manual, "call_model_api", self.model)
        self.assertTrue(worker_manual.process_sample_manually("a", claimed=True)["success"])
        self.assertEqual(self.status("a"), "completed")


class TestP7Queueing(Base):
    def setUp(self):
        super().setUp()
        self.sqs = self.patch(enqueue_utility, "sqs", FakeSQS())
        self.patch(enqueue_utility, "get_queue_url", lambda: "https://sqs.test/queue")
        self.client = self.admin_client()

    def post(self, path, **body):
        return self.client.post(f"/admin/modelprocessing/{path}", json=body).get_json()

    def pending(self):
        status = self.client.get("/admin/modelprocessing/status-api").get_json()
        return {s["job_id"]: s["in_queue"] for s in status["samples"]["pending"]}

    def test_samples_are_queued_once_without_reading_the_queue(self):
        self.add_samples("a", "b", "c")
        self.assertTrue(self.post("queue-sample", sample_id="a")["status"] == "success")
        self.assertTrue(self.post("queue-sample", sample_id="a")["already_queued"])
        self.assertEqual(self.pending(), {"a": True, "b": False, "c": False})
        result = self.post("queue-all-pending")
        self.assertEqual((result["queued_count"], result["skipped_count"]), (2, 1))
        self.assertEqual(self.pending(), {"a": True, "b": True, "c": True})
        self.assertEqual(self.post("check-queue-status", sample_ids=["a", "x"])["queue_status"],
                         {"a": True, "x": False})
        self.assertEqual(sorted(self.sqs.jobs()), ["a", "b", "c"])
        self.assertEqual(self.sqs.receives, 0)

    def test_simultaneous_requests_queue_a_sample_once(self):
        self.add_samples("a")

        def queue(_):
            with app.app_context():
                return enqueue_utility.enqueue({"jobId": "a"})["enqueued"]

        with ThreadPoolExecutor(8) as pool:
            self.assertEqual(sum(pool.map(queue, range(8))), 1)
        self.assertEqual(self.sqs.jobs(), ["a"])

    def test_a_failed_send_can_be_queued_again(self):
        self.add_samples("a")
        with mock.patch.object(self.sqs, "send_message", side_effect=RuntimeError("SQS down")):
            self.assertEqual(self.post("queue-sample", sample_id="a")["status"], "error")
        self.assertEqual(self.pending(), {"a": False})
        self.assertEqual(self.post("queue-sample", sample_id="a")["status"], "success")

    def test_an_expired_message_no_longer_counts(self):
        self.add_samples("a")
        db.session.query(Sample).update({"queued_at": datetime.utcnow() - timedelta(days=5)})
        db.session.commit()
        self.assertEqual(self.pending(), {"a": False})
        self.assertEqual(self.post("queue-sample", sample_id="a")["status"], "success")

    def test_clearing_the_queue_allows_queueing_again(self):
        self.add_samples("a")
        self.post("queue-sample", sample_id="a")
        self.assertEqual(self.post("clear-queue")["status"], "success")
        self.assertEqual(self.pending(), {"a": False})

    def test_completed_samples_are_not_queued(self):
        self.add_samples("a", status="completed")
        self.assertTrue(self.post("queue-sample", sample_id="a")["already_queued"])
        self.assertEqual(self.sqs.jobs(), [])

    def test_the_mark_follows_the_message(self):
        self.add_samples("a", "b")
        self.post("queue-all-pending")
        self.run_queue(["a", "b"], mock.Mock(side_effect=[RuntimeError("model down"), b"csv"]))
        self.assertTrue(self.sample("a").in_queue)  # message kept for a retry
        self.assertIsNone(self.sample("b").queued_at)

    def test_the_page_loads_and_the_edit_form_hides_the_mark(self):
        self.add_samples("a")
        self.post("queue-sample", sample_id="a")
        self.assertIn("Already in queue", self.client.get("/admin/modelprocessing/").text)
        form = self.client.get("/admin/sample/edit/?id=a")
        self.assertEqual(form.status_code, 200)
        self.assertNotIn('name="queued_at"', form.text)


class TestP6Memory(Base):
    def test_a_job_does_not_load_the_web_app(self):
        code = (
            "import sys; from unittest import mock\n"
            "with mock.patch('boto3.client'):\n"
            "    import background_processor as b, sqs_processor\n"
            "with mock.patch('sqs_processor.process_sqs_messages', return_value={}) as run:\n"
            "    assert b.process_sqs_messages(1) and run.called\n"
            "print([m for m in ('server', 'cv2', 'pandas', 'scipy') if m in sys.modules])"
        )
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        done = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
        self.assertEqual(done.stdout.strip().splitlines()[-1:], ["[]"], done.stderr)

    def test_status_polling_does_not_use_up_the_limit(self):
        self.patch(server.limiter, "enabled", True)
        server.limiter.reset()
        self.addCleanup(server.limiter.reset)
        client = app.test_client()
        polls = {client.get("/admin/modelprocessing/status-api").status_code for _ in range(450)}
        self.assertEqual(polls, {302})
        others = [client.get("/admin/login").status_code for _ in range(401)]
        self.assertEqual((others[:400], others[400]), ([200] * 400, 429))


class TestP12Identity(Base):
    def run_message(self, message):
        self.model = mock.Mock(return_value=b"csv")
        self.patch(worker_manual, "call_model_api", self.model)
        queue = FakeSQS()
        queue.send_message(json.dumps(message))
        self.patch(sqs_processor, "get_sqs_client", lambda: queue)
        self.patch(sqs_processor, "get_queue_url", lambda: "https://sqs.test/queue")
        sqs_processor.process_sqs_messages(1)
        return queue

    def test_a_message_for_a_deleted_sample_never_touches_another(self):
        self.add_samples("other")
        db.session.query(Sample).update({"original_filename": "original.jpg"})
        db.session.commit()
        queue = self.run_message({"jobId": "deleted", "s3ObjectKey": "uploads/original/deleted/original.jpg",
                                  "s3BucketName": "test-bucket", "status": "pending"})
        self.model.assert_not_called()
        self.assertEqual((self.status("other"), queue.jobs()), ("pending", []))

    def test_the_image_comes_from_the_database_not_the_message(self):
        self.add_samples("a")
        key = self.sample("a").s3_object_key
        self.run_message({"jobId": "a", "s3ObjectKey": "someone/else.jpg", "s3BucketName": "b", "status": "x"})
        self.assertIn(key, str(self.s3.mock_calls))
        self.assertNotIn("someone/else.jpg", str(self.s3.mock_calls))

    def test_the_job_id_is_all_a_message_needs(self):
        self.add_samples("a")
        self.run_message({"jobId": "a"})
        self.assertEqual(self.status("a"), "completed")

    def test_a_message_without_a_usable_job_id_is_dropped(self):
        self.add_samples("a")
        for message in ({"s3ObjectKey": "up/a/x.jpg"}, {"jobId": None}, {"jobId": {"a": 1}}, ["a"], "a"):
            queue = self.run_message(message)
            self.assertEqual(queue.messages, {}, message)
        self.assertEqual(self.status("a"), "pending")


class TestP13TemporaryFiles(Base):
    def setUp(self):
        super().setUp()
        self.folder = tempfile.mkdtemp(dir=TMP)
        self.patch(tempfile, "tempdir", self.folder)

    def load(self, **data):
        from routes.dynamic_cells_route import load_image_from_request
        with app.test_request_context(method="POST", data=data):
            return load_image_from_request()

    def image(self):
        import cv2
        import numpy
        return cv2.imencode(".png", numpy.full((4, 5, 3), 9, numpy.uint8))[1].tobytes()

    def answer_s3_with(self, side_effect):
        from utilities import aws_utility
        self.patch(aws_utility, "s3_client", mock.Mock(**{"download_fileobj.side_effect": side_effect}))

    def test_an_uploaded_image_leaves_nothing_behind(self):
        self.assertEqual(self.load(image=(io.BytesIO(self.image()), "x.png")).shape, (4, 5, 3))
        self.assertEqual(os.listdir(self.folder), [])

    def test_an_unreadable_upload_leaves_nothing_behind(self):
        self.assertIsNone(self.load(image=(io.BytesIO(b"not an image"), "x.png")))
        self.assertEqual(os.listdir(self.folder), [])

    def test_an_image_from_s3_leaves_nothing_behind(self):
        self.answer_s3_with(lambda Fileobj, **_: Fileobj.write(self.image()) and None)
        self.assertEqual(self.load(s3_object_key="up/a.png").shape, (4, 5, 3))
        self.assertEqual(os.listdir(self.folder), [])

    def test_a_failed_download_leaves_nothing_behind(self):
        self.answer_s3_with(RuntimeError("S3 down"))
        with self.assertRaisesRegex(RuntimeError, "S3 down"):
            self.load(s3_object_key="up/a.png")
        self.assertEqual(os.listdir(self.folder), [])


class TestP14RequestLimits(Base):
    def setUp(self):
        super().setUp()
        self.patch(server.limiter, "enabled", True)
        server.limiter.reset()
        self.addCleanup(server.limiter.reset)
        db.session.add(User(id="ann", name="Ann", email="ann@test", password=hash_password("right"),
                            role=UserRole.ADMIN, hospital="h", location="l"))
        db.session.commit()

    def blocked(self, count=1, address="1.1.1.1", token=None):
        """Make requests and return whether the last one was refused by the limit."""
        headers = {"X-Forwarded-For": address}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        client = app.test_client()
        return [client.get("/api/v1/health", headers=headers).status_code for _ in range(count)][-1] == 429

    def token(self, user_id, secret="test-only"):
        return create_token({"user_id": user_id}, secret, 3600)

    def login(self, password, email="ann@test", address="1.1.1.1"):
        return app.test_client().post("/api/v1/login", headers={"X-Forwarded-For": address},
                                      json={"role": "ADMIN", "email": email, "password": password})

    def test_one_user_cannot_block_another_at_the_same_address(self):
        self.assertTrue(self.blocked(401, token=self.token("u1")))
        self.assertFalse(self.blocked(token=self.token("u2")))
        self.assertFalse(self.blocked())

    def test_a_user_has_one_limit_across_addresses(self):
        self.assertFalse(self.blocked(400, address="1.1.1.1", token=self.token("u1")))
        self.assertTrue(self.blocked(address="2.2.2.2", token=self.token("u1")))

    def test_without_a_sign_in_each_address_has_its_own_limit(self):
        self.assertTrue(self.blocked(401, address="1.1.1.1"))
        self.assertFalse(self.blocked(address="2.2.2.2"))

    def test_a_forged_address_or_token_gives_no_new_allowance(self):
        self.assertFalse(self.blocked(400, address="1.1.1.1"))
        self.assertTrue(self.blocked(address="9.9.9.9, 1.1.1.1"))
        self.assertTrue(self.blocked(token=self.token("u1", secret="forged")))

    def test_an_admin_session_counts_as_that_user(self):
        client = self.admin_client()
        codes = [client.get("/admin/login").status_code for _ in range(401)]
        self.assertEqual((codes[399], codes[400]), (302, 429))
        g.pop("_login_user", None)  # the test's shared app context keeps the login
        self.assertEqual(app.test_client().get("/admin/login").status_code, 200)

    def test_password_guessing_is_stopped_for_that_account_and_address_only(self):
        self.assertEqual({self.login("wrong").status_code for _ in range(10)}, {401})
        blocked = self.login("right")
        self.assertEqual(blocked.status_code, 429)
        self.assertIn("Too many requests", blocked.get_json()["message"])
        self.assertNotEqual(self.login("wrong", address="2.2.2.2").status_code, 429)
        self.assertEqual(self.login("x", email="other@test").status_code, 404)

    def test_trying_many_accounts_from_one_address_is_stopped(self):
        codes = [self.login("x", email=f"user{n}@test").status_code for n in range(101)]
        self.assertEqual((set(codes[:100]), codes[100]), ({404}, 429))

    def test_successful_logins_do_not_count_as_failures(self):
        with mock.patch("routes.login_route.ACCESS_TOKEN_EXPIRY", "3600"):
            self.assertEqual({self.login("right").status_code for _ in range(12)}, {200})

    def test_admin_password_guessing_is_stopped(self):
        post = lambda password: app.test_client().post(
            "/admin/login", data={"email": "ann@test", "password": password}).status_code
        self.assertEqual({post("wrong") for _ in range(10)}, {200})
        self.assertEqual(post("right"), 429)


class UploadBase(Base):
    """Uploads through the real routes, with S3 replaced by a dictionary."""

    def setUp(self):
        super().setUp()
        self.stored = {}
        self.bucket = self.patch(aws_utility, "s3_client", mock.Mock())
        self.bucket.upload_fileobj.side_effect = lambda f, _bucket, key: self.stored.update({key: f.read()})
        for role in UserRole:
            db.session.add(User(id=role.name, name="n", email=f"{role.name}@test", password="x", role=role,
                                hospital="h", location="l"))
        db.session.commit()

    def post(self, path, role="UPLOADER", **data):
        token = create_token({"user_id": role, "role": role}, "test-only", 3600)
        return app.test_client().post(f"/api/v1/{path}", data=data, headers={"Authorization": f"Bearer {token}"})

    def upload(self, content, name="x.jpg", role="UPLOADER"):
        return self.post("upload_img", role, image=(io.BytesIO(content), name), patientId="P1")

    def picture(self, image_format, **options):
        from PIL import Image
        import utilities.image_utility  # noqa: F401, enables HEIC
        picture = Image.new("RGB", (64, 48), (200, 40, 90))
        exif = Image.Exif()
        exif[0x010F] = "SecretMaker"
        buffer = io.BytesIO()
        picture.save(buffer, image_format, exif=exif.tobytes(), **options)
        self.assertIn(b"SecretMaker", buffer.getvalue())
        return buffer.getvalue()

    def assert_nothing_changed(self):
        db.session.remove()
        self.assertEqual((Sample.query.count(), Patient.query.count(), self.stored), (0, 0, {}))


class TestP8FailedUploads(UploadBase):
    def setUp(self):
        super().setUp()
        self.refusal = ClientError({"Error": {"Code": "InvalidAccessKeyId", "Message": "secret detail"}}, "PutObject")

    def refuse(self):
        self.bucket.upload_fileobj.side_effect = self.refusal

    def test_an_image_s3_refuses_is_reported_and_not_saved(self):
        self.refuse()
        response = self.upload(self.picture("JPEG"))
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("secret detail", response.text)
        self.assert_nothing_changed()

    def test_a_failed_upload_keeps_the_patients_annotations_completed(self):
        self.assertEqual(self.upload(self.picture("JPEG")).status_code, 200)
        patient_id = Patient.query.one().patient_id
        db.session.add(PatientAnnotation(user_id="ANNONATOR", patient_id=patient_id, annotation_completed=True))
        db.session.commit()
        self.refuse()
        self.upload(self.picture("JPEG"))
        db.session.remove()
        self.assertTrue(PatientAnnotation.query.one().annotation_completed)
        self.bucket.upload_fileobj.side_effect = None
        self.assertEqual(self.upload(self.picture("JPEG")).status_code, 200)
        db.session.remove()
        self.assertFalse(PatientAnnotation.query.one().annotation_completed)

    def test_a_report_s3_refuses_is_not_saved(self):
        db.session.add(Patient(patient_id="p", user_typed_id="P1", pulmonologist_id="UPLOADER"))
        db.session.commit()
        self.refuse()
        response = self.post("pulmo/upload-report", report=(io.BytesIO(b"text"), "r.txt"), patientId="p")
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("secret detail", response.text)
        db.session.remove()
        self.assertIsNone(Patient.query.one().pulmonologist_report_s3_key)

    def test_an_annotation_file_s3_refuses_is_not_saved(self):
        self.upload(self.picture("JPEG"))
        job_id = Sample.query.one().job_id
        self.refuse()
        annotation = dict(job_id=job_id, image_quality="true", cellTypeCounts='{"a": 1}')
        response = self.post("annotate", "ANNONATOR", annotations_csv=(io.BytesIO(b"x,y"), "a.csv"), **annotation)
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("secret detail", response.text)
        self.assertEqual(SampleAnnotation.query.count(), 0)
        self.bucket.upload_fileobj.side_effect = None
        response = self.post("annotate", "ANNONATOR", annotations_csv=(io.BytesIO(b"x,y"), "a.csv"), **annotation)
        self.assertEqual(response.status_code, 201)


class TestP17Heic(UploadBase):
    def test_a_heic_photo_is_stored_as_a_clean_jpeg(self):
        import cv2
        import numpy
        response = self.upload(self.picture("HEIF", quality=95), "IMG_1.HEIC")
        self.assertEqual(response.status_code, 200)
        (key, content), = self.stored.items()
        self.assertTrue(key.endswith("/original.jpg"))
        self.assertEqual(Sample.query.one().s3_object_key, key)
        self.assertNotIn(b"SecretMaker", content)
        pixels = cv2.imdecode(numpy.frombuffer(content, numpy.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(pixels.shape, (48, 64, 3))
        self.assertLess(abs(pixels[20, 20].astype(int) - [90, 40, 200]).max(), 8)

    def test_a_heic_photo_keeps_its_colour_profile(self):
        from PIL import Image, ImageCms
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        self.upload(self.picture("HEIF", icc_profile=profile), "a.heic")
        (_, content), = self.stored.items()
        self.assertEqual(Image.open(io.BytesIO(content)).info.get("icc_profile"), profile)

    def test_other_formats_keep_their_format_and_lose_hidden_details(self):
        for image_format, name in (("JPEG", "original.JPG"), ("PNG", "original.png")):
            self.stored.clear()
            self.assertEqual(self.upload(self.picture(image_format), name).status_code, 200)
            (key, content), = self.stored.items()
            self.assertEqual(key.split("/")[-1], name)
            self.assertNotIn(b"SecretMaker", content)

    def test_a_jpeg_named_heic_gets_the_right_name(self):
        self.upload(self.picture("JPEG"), "a.HEIC")
        self.assertTrue(list(self.stored)[0].endswith("/original.jpg"))

    def test_an_unreadable_file_is_refused(self):
        for content in (b"not an image", self.picture("JPEG")[:400], self.picture("HEIF")[:300]):
            response = self.upload(content, "a.heic")
            self.assertEqual(response.status_code, 400)
            self.assertIn("could not be read", response.get_json()["message"])
        self.assert_nothing_changed()


class TestP18UploadRole(UploadBase):
    def test_only_uploaders_can_upload(self):
        for role in ("ANNONATOR", "ADMIN"):
            self.assertEqual(self.upload(self.picture("JPEG"), role=role).status_code, 403)
        self.assert_nothing_changed()
        self.assertEqual(self.upload(self.picture("JPEG")).status_code, 200)


class TestP9SecretKey(unittest.TestCase):
    def test_the_app_does_not_start_without_a_secret_key(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for key in (None, ""):
            env = {k: v for k, v in os.environ.items() if k != "SECRET_KEY"}
            if key is not None:
                env["SECRET_KEY"] = key
            code = "from unittest import mock\nwith mock.patch('boto3.client'):\n    import server"
            done = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("SECRET_KEY is not set", done.stderr)


class TestP10Cleanup(Base):
    LOG = "Generated SECRET_KEY for this session: abc\nhttps://sqs.test/queue\nReset 1 stuck processing samples"

    def post(self, returncode=0):
        client = self.admin_client()
        done = subprocess.CompletedProcess([], returncode, stdout=self.LOG, stderr=self.LOG)
        with mock.patch("subprocess.run", return_value=done):
            return client.post("/admin/cleanup-stuck-samples")

    def test_only_old_samples_are_reset_and_no_log_is_returned(self):
        self.add_samples("old", status="processing", age_minutes=600)
        self.add_samples("running", status="processing", age_minutes=5)
        response = self.post()
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("SECRET_KEY", response.text)
        self.assertNotIn("sqs.test", response.text)
        self.assertEqual(response.get_json()["reset_count"], 1)
        self.assertEqual((self.status("old"), self.status("running")), ("pending", "processing"))

    def test_an_error_shows_no_detail(self):
        error = mock.Mock(side_effect=RuntimeError(self.LOG))
        with mock.patch.object(worker_manual, "reset_stuck_samples", error, create=True):
            response = self.post(returncode=1)
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("SECRET_KEY", response.text)

    def test_login_is_required(self):
        self.assertEqual(app.test_client().post("/admin/cleanup-stuck-samples").status_code, 302)


class TestP11BackgroundProcesses(Base):
    URL = "/health/background-processes"

    def test_login_is_required(self):
        self.assertEqual(app.test_client().get(self.URL).status_code, 302)

    def test_admin_sees_jobs_without_a_new_process(self):
        client = self.admin_client()
        with mock.patch("subprocess.run", side_effect=AssertionError("started a process")):
            response = client.get(self.URL)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["status"], "ok")


if __name__ == "__main__":
    unittest.main()
