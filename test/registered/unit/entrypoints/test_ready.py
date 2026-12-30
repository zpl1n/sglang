import asyncio
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.entrypoints import http_server
from sglang.srt.managers.tokenizer_manager import ServerStatus, TokenizerManager
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _call_endpoint(
    handler,
    *,
    is_pause: bool = False,
    gracefully_exit: bool = False,
    server_status: ServerStatus = ServerStatus.Up,
):
    tokenizer_manager = TokenizerManager.__new__(TokenizerManager)
    tokenizer_manager.is_pause = is_pause
    tokenizer_manager.gracefully_exit = gracefully_exit
    tokenizer_manager.server_status = server_status

    prior_state = http_server.get_global_state()
    http_server.set_global_state(SimpleNamespace(tokenizer_manager=tokenizer_manager))
    try:
        return asyncio.run(handler())
    finally:
        http_server._global_state = prior_state


class TestReadyEndpoint(CustomTestCase):
    def call_ready(self, **state):
        return _call_endpoint(http_server.ready, **state)

    def test_ready_while_accepting_requests(self):
        self.assertEqual(self.call_ready().status_code, 200)

    def test_not_ready_while_paused(self):
        self.assertEqual(self.call_ready(is_pause=True).status_code, 503)

    def test_not_ready_while_starting(self):
        self.assertEqual(
            self.call_ready(server_status=ServerStatus.Starting).status_code, 503
        )

    def test_not_ready_while_gracefully_exiting(self):
        self.assertEqual(self.call_ready(gracefully_exit=True).status_code, 503)


class TestStrictHealthGenerate(CustomTestCase):
    @contextmanager
    def probe(self, stream, *, mode="prefill", timeout=2, bypass=False):
        manager = TokenizerManager.__new__(TokenizerManager)
        manager.is_pause = False
        manager.gracefully_exit = False
        manager.server_status = ServerStatus.Up
        manager.is_generation = True
        # An unrelated scheduler heartbeat must not satisfy our probe.
        manager.last_receive_tstamp = float("inf")
        manager.create_health_check_rid = Mock(return_value="health-probe")
        manager.finish_health_check = Mock()
        manager.generate_request = Mock(side_effect=stream)
        request = SimpleNamespace(url=SimpleNamespace(path="/health_generate"))
        with (
            patch.object(
                http_server, "_global_state", SimpleNamespace(tokenizer_manager=manager)
            ),
            patch.object(
                http_server,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_mode=mode),
            ),
            patch.object(http_server, "HEALTH_CHECK_TIMEOUT", timeout),
            http_server.envs.SGLANG_DIAG_BYPASS_HEALTH_GENERATE.override(bypass),
        ):
            yield manager, request
        if bypass:
            manager.create_health_check_rid.assert_not_called()
            manager.generate_request.assert_not_called()
            manager.finish_health_check.assert_not_called()
        else:
            manager.create_health_check_rid.assert_called_once()
            manager.finish_health_check.assert_called_once_with("health-probe")

    def test_pd_probe_completes_with_its_own_result(self):
        async def generate(gri, request):
            yield {"meta_info": {"id": gri.rid, "finish_reason": {"type": "length"}}}

        for mode in ("prefill", "decode"):
            with (
                self.subTest(mode=mode),
                self.probe(generate, mode=mode) as (manager, request),
            ):
                manager.last_receive_tstamp = 0
                response = asyncio.run(
                    http_server.health_generate(request, wait_for_probe=True)
                )
                self.assertEqual(response.status_code, 200)
                manager.generate_request.assert_called_once()
                gri, received = manager.generate_request.call_args.args
                self.assertIs(received, request)
                self.assertEqual(gri.rid, "health-probe")
                self.assertEqual(gri.bootstrap_host, http_server.FAKE_BOOTSTRAP_HOST)
                self.assertEqual(gri.bootstrap_room, 0)

    def test_unrelated_heartbeat_cannot_mask_failure(self):
        async def generate(gri, request):
            if outcome == "timeout":
                await asyncio.Future()
            if outcome == "abort":
                yield {"meta_info": {"id": gri.rid, "finish_reason": {"type": "abort"}}}

            if outcome == "wrong_rid":
                yield {
                    "meta_info": {
                        "id": "unrelated",
                        "finish_reason": {"type": "length"},
                    }
                }

        for outcome in ("abort", "empty", "timeout", "wrong_rid"):
            with (
                self.subTest(outcome=outcome),
                self.probe(generate, timeout=0.05) as (_, request),
            ):
                response = asyncio.run(
                    http_server.health_generate(request, wait_for_probe=True)
                )
                self.assertEqual(response.status_code, 503)

    def test_diagnostic_bypass_cannot_certify_a_probe(self):
        with self.probe(None, bypass=True) as (_, request):
            response = asyncio.run(
                http_server.health_generate(request, wait_for_probe=True)
            )
            self.assertEqual(response.status_code, 503)

    def test_cancellation_releases_probe(self):
        async def cancel_probe():
            started = asyncio.Event()

            async def generate(gri, request):
                started.set()
                await asyncio.Future()
                yield {}

            with self.probe(generate) as (_, request):
                task = asyncio.create_task(
                    http_server.health_generate(request, wait_for_probe=True)
                )
                await asyncio.wait_for(started.wait(), timeout=1)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

        asyncio.run(cancel_probe())


class TestSageMakerPingEndpoint(CustomTestCase):
    def call_ping(self, **state):
        return _call_endpoint(http_server.sagemaker_health, **state)

    def test_ping_unavailable_while_starting(self):
        """/ping must not report healthy before warmup finishes."""
        self.assertEqual(
            self.call_ping(server_status=ServerStatus.Starting).status_code, 503
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
