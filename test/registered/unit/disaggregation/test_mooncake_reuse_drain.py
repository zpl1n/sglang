"""CPU-only tests of Mooncake ownership and drain barriers during PD handoff."""

import concurrent.futures
import socket
import threading
import unittest
from queue import SimpleQueue
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import zmq

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake import conn
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestRegistrationHandoff(unittest.TestCase):
    def setUp(self):
        m = self.manager = conn.MooncakeKVManager.__new__(conn.MooncakeKVManager)
        m.disaggregation_mode = DisaggregationMode.PREFILL
        m._stopped = False
        m._control_wakeup = None
        m.server_args = SimpleNamespace(enable_pd_role_switch=True)
        m.deferred_bootstrap = None
        m.enable_staging = False
        m._staging_keys = {}
        m._draft_head_packer = None
        m._worker_threads = []
        m.server_socket = MagicMock()
        m._zmq_ctx = MagicMock()
        m._socket_lock = threading.Lock()
        m._socket_cache = {"old": MagicMock()}
        m._monitor_cache = {"old": MagicMock()}
        m._tp_up_scratch = MagicMock()
        m.transport = self.transport = MagicMock(transfer_failed=False)
        m.request_status = {}
        m._staging_outstanding = {}
        m._deferred_ack_targets = {}
        m._deferred_ack_poisoned_rooms = set()
        m._heartbeat_shutdown = threading.Event()
        m.connection_pool = {"endpoint": "old"}
        m.connection_lock = threading.Lock()
        m.session_pool_lock = threading.Lock()
        m.session_pool = {"old": MagicMock()}

    def test_handoff_drains_workers_and_detaches_only_transport(self):
        m = self.manager
        queue = SimpleQueue()
        m.transfer_queues = [queue]
        m.executors = [MagicMock()]
        executor = m.executors[0]
        heartbeat_session = m.session_pool["old"]
        worker = threading.Thread(target=queue.get, daemon=True)
        worker.start()
        m._worker_threads.append(worker)
        executor.shutdown.side_effect = lambda **_: self.assertFalse(worker.is_alive())
        self.assertIs(m.teardown(preserve_registration=True), self.transport)
        executor.shutdown.assert_called_once_with(wait=True)
        self.assertFalse(worker.is_alive())
        self.assertTrue(m._heartbeat_shutdown.is_set())
        self.assertIsNone(m.transport)
        self.transport.close.assert_not_called()
        self.assertEqual(m.connection_pool, {})
        self.assertEqual(m.session_pool, {})
        heartbeat_session.close.assert_called_once_with()
        self.assertEqual(m._socket_cache, {})
        self.assertEqual(m._monitor_cache, {})
        m.server_socket.close.assert_called_once_with(linger=0)
        m._zmq_ctx.destroy.assert_called_once_with(linger=0)
        with self.assertRaisesRegex(RuntimeError, "already stopped"):
            m.teardown(preserve_registration=True)

    def test_control_recv_wakes_before_long_poll_expires(self):
        m = self.manager
        m._handoff_timeout_s = 1
        m._zmq_ctx = zmq.Context()
        self.addCleanup(m._zmq_ctx.destroy, linger=0)
        m.server_socket = m._zmq_ctx.socket(zmq.PULL)
        m.server_socket.bind("inproc://handoff-control")
        sender = m._zmq_ctx.socket(zmq.PUSH)
        sender.connect("inproc://handoff-control")
        recv = m._make_control_recv()
        reader, writer = m._control_wakeup
        self.addCleanup(reader.close)
        self.addCleanup(writer.close)
        frames = [b"control", b"payload"]
        received = []
        parked = threading.Event()
        original_poll = zmq.Poller.poll

        def long_poll(poller, timeout=None):
            # Only the second poll has no pending control data. An explicit
            # wakeup must interrupt it before the one-second join deadline.
            if received:
                parked.set()
            return original_poll(poller, 3000)

        def worker_fn():
            received.append(recv())
            received.append(recv())

        worker = threading.Thread(target=worker_fn, daemon=True)
        m._worker_threads.append(worker)
        with patch.object(zmq.Poller, "poll", long_poll):
            sender.send_multipart(frames)
            worker.start()
            try:
                self.assertTrue(parked.wait(2))
                self.assertEqual(received, [frames])
                self.assertIs(m.teardown(preserve_registration=True), self.transport)
            finally:
                if worker.is_alive():
                    # A broken wakeup must not strand a worker in recv_multipart
                    # while the test cleans up the ZMQ context.
                    sender.send_multipart(frames)
                    worker.join(timeout=4)

        self.assertFalse(worker.is_alive())
        self.assertEqual(received, [frames, None])
        self.assertIsNone(m._control_wakeup)
        self.assertEqual((reader.fileno(), writer.fileno()), (-1, -1))

    def test_no_wakeup_for_fixed_role_or_deferred_bootstrap(self):
        m = self.manager
        m.server_args.enable_pd_role_switch = False
        self.assertIs(m._make_control_recv(), m.server_socket.recv_multipart)
        self.assertIsNone(m._control_wakeup)

        m.server_args.enable_pd_role_switch = True
        m.deferred_bootstrap = object()
        m._handle_bootstrap_message = MagicMock(return_value=True)
        m.server_socket.recv_multipart.return_value = [b"bootstrap"]
        recv = m._make_control_recv()
        self.assertIsNone(recv())
        m._handle_bootstrap_message.assert_called_once_with([b"bootstrap"])
        self.assertIsNone(m._control_wakeup)

    def test_ordinary_teardown_keeps_cold_path(self):
        m = self.manager
        executor = MagicMock()
        m.executors = [executor]
        self.assertIsNone(m.teardown())
        executor.shutdown.assert_called_once_with(wait=False, cancel_futures=True)
        self.transport.close.assert_called_once_with()

    def test_defer_registration_only_inside_handoff(self):
        m = self.manager
        m._kv_args_registrations = MagicMock(return_value=["kv"])
        with patch.object(conn, "defer_registration", return_value=True):
            m.register_buffer_to_engine()
            self.transport.register_all.assert_not_called()
        with patch.object(conn, "defer_registration", return_value=False):
            m.register_buffer_to_engine()
            self.transport.register_all.assert_called_once_with(["kv"])

    def assert_retained(self, message):
        with self.assertRaisesRegex(RuntimeError, message):
            self.manager.teardown(preserve_registration=True)
        self.assertIs(self.manager.transport, self.transport)
        self.transport.close.assert_not_called()

    def test_worker_timeout_keeps_sockets_and_registration(self):
        m = self.manager
        release = threading.Event()
        wakeup = m._control_wakeup = socket.socketpair()
        for endpoint in wakeup:
            self.addCleanup(endpoint.close)
        worker = threading.Thread(target=release.wait, daemon=True)
        m._handoff_timeout_s = 0.05
        m._worker_threads = [worker]
        worker.start()
        try:
            self.assert_retained("worker drain timed out")
            m.server_socket.close.assert_not_called()
            m._zmq_ctx.destroy.assert_not_called()
            self.assertTrue(worker.is_alive())
            self.assertIs(m._control_wakeup, wakeup)
            for endpoint in wakeup:
                self.assertNotEqual(endpoint.fileno(), -1)
        finally:
            release.set()
            worker.join(timeout=2)

    def test_rebootstrap_future_timeout_keeps_registration(self):
        m = self.manager
        m._handoff_timeout_s = 0.05
        release = threading.Event()
        started = threading.Event()

        def recompute():
            started.set()
            release.wait()

        with concurrent.futures.ThreadPoolExecutor(1) as executor:
            m._prefill_recompute_executor = executor
            executor.submit(recompute)
            try:
                self.assertTrue(started.wait(2))
                self.assert_retained("executor drain timed out")
            finally:
                release.set()

    def test_late_worker_failure_rechecked_after_join(self):
        m = self.manager

        def worker_fn():
            m._heartbeat_shutdown.wait()
            m.transport.transfer_failed = True

        worker = threading.Thread(target=worker_fn, daemon=True)
        m._worker_threads = [worker]
        worker.start()
        self.assert_retained("failed transfers")
        self.assertFalse(worker.is_alive())

    def test_shutdown_error_keeps_registration(self):
        m = self.manager
        executor = MagicMock()
        executor.shutdown.side_effect = RuntimeError("executor unavailable")
        m.executors = [executor]
        self.assert_retained("executor unavailable")

    def test_control_socket_close_failure_keeps_registration(self):
        self.manager.server_socket.close.side_effect = RuntimeError("close failed")
        self.assert_retained("close failed")

    def test_open_room_prevents_handoff(self):
        self.manager.request_status[7] = KVPoll.WaitingForInput
        self.assert_retained("outstanding PD rooms")

    def test_unacknowledged_abort_prevents_handoff(self):
        self.manager._deferred_abort_ack_tracker = {7: object()}
        self.assert_retained("outstanding PD rooms")

    def test_failed_send_still_unsafe_after_cleanup(self):
        self.manager.enable_deferred_decode_kv_release = False
        self.manager._poison_unsettled_send(7)
        self.assert_retained("failed transfers")

    def test_remote_failure_survives_receiver_clear(self):
        receiver = conn.MooncakeKVReceiver.__new__(conn.MooncakeKVReceiver)
        receiver._owns_bootstrap_room = True
        receiver.conclude_state = KVPoll.Failed
        receiver.kv_mgr = self.manager
        with patch.object(conn.CommonKVReceiver, "_clear"):
            receiver._clear()
        self.assert_retained("failed transfers")

    def test_temporary_registration_prevents_handoff(self):
        self.manager._staging_keys[17] = object()
        self.assert_retained("Temporary Mooncake")


if __name__ == "__main__":
    unittest.main()
