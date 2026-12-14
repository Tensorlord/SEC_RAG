"""Offline SEC boundary: retry/redirect budget and terminal denial."""

import json
import multiprocessing
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from sec_rag.bulk.sec_http import SecHttpClient, SharedSecBudget


def _budget_worker(config, results):
    SharedSecBudget(config).acquire()
    results.put(time.time())


class SecHttpTests(unittest.TestCase):
    def test_independent_processes_share_a_single_budget(self):
        fixture = json.loads(
            (Path(__file__).parent / "fixtures/bulk/sec_http_retry_redirect.v1.json").read_text()
        )
        config = fixture["config"].copy()
        expected = fixture["expected"]
        with tempfile.TemporaryDirectory() as folder:
            config["budget_database"] = str(Path(folder) / config["budget_database"])
            context = multiprocessing.get_context("spawn")
            results = context.Queue()
            workers = [
                context.Process(target=_budget_worker, args=(config, results))
                for _ in range(expected["parallel_workers"])
            ]
            for worker in workers:
                worker.start()
            timestamps = sorted(
                results.get(timeout=expected["process_timeout_seconds"]) for _ in workers
            )
            for worker in workers:
                worker.join(timeout=expected["process_timeout_seconds"])
                self.assertEqual(worker.exitcode, 0)
            results.close()
            for before, after in zip(timestamps, timestamps[1:], strict=False):
                self.assertGreaterEqual(
                    after - before, expected["minimum_gap"] - expected["elapsed_tolerance"]
                )

    def test_retries_redirects_and_separate_clients_share_budget(self):
        fixture = json.loads(
            (Path(__file__).parent / "fixtures/bulk/sec_http_retry_redirect.v1.json").read_text()
        )
        requests, timestamps = [], []

        def respond(request):
            scenario = fixture["responses"][len(requests)]
            requests.append(str(request.url))
            timestamps.append(time.time())
            self.assertEqual(request.headers["user-agent"], fixture["identity"])
            return httpx.Response(
                scenario["status"], headers=scenario["headers"], content=scenario["body"].encode()
            )

        config = fixture["config"].copy()
        with tempfile.TemporaryDirectory() as folder:
            config["budget_database"] = str(Path(folder) / config["budget_database"])
            with (
                patch.dict(
                    os.environ, {config["identity_environment_variable"]: fixture["identity"]}
                ),
                SecHttpClient(config, transport=httpx.MockTransport(respond)) as client,
            ):
                result = client.get(fixture["url"])
                other = SharedSecBudget(config)
                other.acquire()
                timestamps.append(time.time())
                mismatched = {**config, "requests_per_second": fixture["expected"]["rate_mismatch"]}
                with self.assertRaises(ValueError):
                    SharedSecBudget(mismatched)
            self.assertEqual(result.content.decode(), fixture["expected"]["body"])
            self.assertEqual(requests, fixture["expected"]["urls"])
            for before, after in zip(timestamps, timestamps[1:], strict=False):
                self.assertGreaterEqual(
                    after - before,
                    fixture["expected"]["minimum_gap"] - fixture["expected"]["elapsed_tolerance"],
                )

    def test_forbidden_is_terminal_without_retries(self):
        fixture = json.loads(
            (Path(__file__).parent / "fixtures/bulk/sec_http_denied.v1.json").read_text()
        )
        requests = []

        def respond(request):
            requests.append(request)
            return httpx.Response(fixture["response_status"])

        config = fixture["config"].copy()
        with tempfile.TemporaryDirectory() as folder:
            config["budget_database"] = str(Path(folder) / config["budget_database"])
            with (
                patch.dict(
                    os.environ, {config["identity_environment_variable"]: fixture["identity"]}
                ),
                SecHttpClient(config, transport=httpx.MockTransport(respond)) as client,
                self.assertRaises(httpx.HTTPStatusError),
            ):
                client.get(fixture["url"])
            self.assertEqual(len(requests), fixture["expected_requests"])


if __name__ == "__main__":
    unittest.main()
