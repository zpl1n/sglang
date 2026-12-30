"""CPU tests for the Qwen4 embedded TP2 placement, without creating an engine."""

import os
import sys
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch.distributed as dist

from sglang.srt import runtime_context as rc
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.server_args import ServerArgs
from sglang.srt.weight_sync.qwen4_tp_context import build_tp2_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def group(ranks, rank, gpu):
    return SimpleNamespace(
        ranks=list(ranks),
        world_size=len(ranks),
        rank_in_group=ranks.index(rank),
        local_rank=gpu,
        cpu_group=object(),
        device_group=object(),
    )


class BufferState:
    @classmethod
    def set_dp_buffer_len(cls, total, local, padding, tokens, device_tokens):
        cls._global_dp_buffer_len = total
        cls._local_dp_buffer_len = local
        cls._dp_max_padding = padding
        cls._global_num_tokens = tokens
        cls._global_num_tokens_gpu = device_tokens


@contextmanager
def engine(rank, *, reject_peer=False, strided=False):
    # Exercise the real position derivations and config bags on a CPU host.
    # No device probing or checkpoint resolution is needed for the fixture.
    args = ServerArgs(model_path="dummy", device="npu", tp_size=4)
    declare_resolution(args, "fixture", max_running_requests=9, load_format="auto")
    args._resolution_finished = True
    gpu = rank + 4
    context = rc.create_context(
        args, role="scheduler", ranks=rc.SpawnRanks(world_rank=rank, gpu_id=gpu)
    )
    world = group(range(4), rank, gpu)
    tp = group(range(4), rank, gpu)
    context.parallel.override_permanently(
        world_group=world,
        tp_group=tp,
        attn_tp_group=tp,
        moe_tp_group=tp,
        pp_group=group([rank], rank, gpu),
        moe_ep_group=group([rank], rank, gpu),
        moe_dp_group=group([rank], rank, gpu),
        attn_cp_group=group([rank], rank, gpu),
    )
    ps = SimpleNamespace(
        _WORLD=world,
        _TP=tp,
        _ATTN_TP=tp,
        _MOE_TP=tp,
        init_model_parallel_group=Mock(
            side_effect=lambda ranks, **kw: group(
                next(g for g in ranks if rank in g), rank, kw["local_rank"]
            )
        ),
    )
    attention = SimpleNamespace(ATTN_TP_CONTEXT=object(), AttnTpContext=object)
    original = attention.ATTN_TP_CONTEXT
    BufferState.set_dp_buffer_len(8, 2, True, [1], object())
    dp = SimpleNamespace(
        _DpGatheredBufferWrapper=BufferState, initialize_dp_attention=Mock()
    )
    moe = SimpleNamespace(initialize_moe_config=Mock())
    modules = {
        "sglang.srt.distributed": SimpleNamespace(parallel_state=ps),
        "sglang.srt.layers.dp_attention": dp,
        "sglang.srt.layers.moe.utils": moe,
        "sglang.srt.layers.layer_boundary.adapters": SimpleNamespace(
            attention=attention
        ),
        "sglang.srt.layers.layer_boundary.adapters.attention": attention,
    }

    def vote(out, local_error, *, group):
        assert group is world.cpu_group and rc.get_context() is context
        out[:] = [local_error] * 4
        if reject_peer:
            out[(rank + 1) % 4] = "peer refused"

    with (
        patch.dict(os.environ, SGLANG_QWEN4_PD_STRIDED="1" if strided else "0"),
        rc.use_context(context),
        patch.dict(sys.modules, modules),
        patch.object(dist, "all_gather_object", side_effect=vote),
    ):
        yield SimpleNamespace(
            server_args=args,
            ps=ps,
            context=context,
            attention=attention,
            original=original,
            moe=moe,
            dp=dp,
        )


class TestEmbeddedTP2(unittest.TestCase):
    def test_strided_and_adjacent_groups(self):
        for strided in (False, True):
            for rank in range(4):
                exchanges = [object(), object()]
                with (
                    self.subTest(rank=rank, strided=strided),
                    engine(rank, strided=strided) as scheduler,
                    patch.object(dist, "new_group", side_effect=exchanges) as create,
                ):
                    binding = build_tp2_context(scheduler)
                    replica, local = (
                        (rank % 2, rank // 2) if strided else divmod(rank, 2)
                    )
                    self.assertEqual((binding.replica, binding.rank), (replica, local))
                    if strided:
                        self.assertEqual(
                            create.call_args_list,
                            [
                                call(ranks=[0, 1], backend="hccl"),
                                call(ranks=[2, 3], backend="hccl"),
                            ],
                        )
                        self.assertIs(binding.exchange_group, exchanges[rank // 2])
                    else:
                        create.assert_not_called()
                        self.assertIsNone(binding.exchange_group)
                    with binding.activate():
                        p = rc.get_parallel()
                        self.assertEqual(
                            (
                                p.tp_rank,
                                p.attn_tp_rank,
                                p.moe_tp_rank,
                                p.launch_world_rank,
                            ),
                            (local,) * 4,
                        )
                        self.assertEqual(rc.get_device().gpu_id, rank + 4)
                        pairs = [[0, 2], [1, 3]] if strided else [[0, 1], [2, 3]]
                        self.assertEqual(p.tp_group.ranks, pairs[replica])
                        for g in (p.world_group, p.attn_tp_group, p.moe_tp_group):
                            self.assertIs(g, p.tp_group)
                        self.assertIs(
                            scheduler.attention.ATTN_TP_CONTEXT, binding._attention
                        )
                    self.assertIs(rc.get_context(), scheduler.context)
                    self.assertIs(
                        scheduler.attention.ATTN_TP_CONTEXT, scheduler.original
                    )

    def test_mismatched_partition_fails_before_group_creation(self):
        def disagree(out, vote, *, group):
            out[:] = [vote] * 4
            out[1] = (None, ((0, 1), (2, 3)))

        with (
            engine(3, strided=True) as scheduler,
            patch.object(dist, "all_gather_object", side_effect=disagree),
            patch.object(dist, "new_group") as create,
        ):
            with self.assertRaisesRegex(RuntimeError, "preflight failed"):
                build_tp2_context(scheduler)
            scheduler.ps.init_model_parallel_group.assert_not_called()
            create.assert_not_called()

    def test_placement_and_reentry(self):
        for rank in range(4):
            with self.subTest(rank=rank), engine(rank) as scheduler:
                source = scheduler.context
                binding = build_tp2_context(scheduler)
                raw = binding.server_args._raw_input
                self.assertEqual(raw["mem_fraction_static"], 0.93)
                self.assertEqual(raw["tp_size"], 2)
                replica, local = divmod(rank, 2)
                self.assertEqual((binding.replica, binding.rank), (replica, local))
                self.assertIs(rc.get_context(), source)
                self.assertEqual(rc.get_schedule().max_running_requests, 9)
                self.assertEqual(rc.get_model().load_format, "auto")
                ps = scheduler.ps
                original_tokens = BufferState._global_num_tokens_gpu
                for iteration in range(2):
                    with binding.activate():
                        self.assertIs(rc.get_context(), binding.context)
                        rc.assert_published(binding.server_args, role="scheduler")
                        p = rc.get_parallel()
                        self.assertEqual((p.tp_size, p.launch_world_size), (2, 2))
                        self.assertEqual(
                            (
                                p.tp_rank,
                                p.moe_tp_rank,
                                p.attn_tp_rank,
                                p.launch_world_rank,
                            ),
                            (local,) * 4,
                        )
                        self.assertEqual(rc.get_device().gpu_id, rank + 4)
                        self.assertEqual(p.tp_group.ranks, [[0, 1], [2, 3]][replica])
                        for g in (
                            p.moe_tp_group,
                            p.attn_tp_group,
                            p.world_group,
                            ps._TP,
                            ps._ATTN_TP,
                            ps._MOE_TP,
                            ps._WORLD,
                        ):
                            self.assertIs(g, p.tp_group)
                        self.assertIs(p.moe_ep_group, source.parallel.moe_ep_group)
                        self.assertIs(p.pp_group, source.parallel.pp_group)
                        self.assertEqual(binding.server_args.tp_size, 2)
                        self.assertEqual(rc.get_model().load_format, "dummy")
                        self.assertFalse(rc.get_model().is_startup_weight_load_overlap)
                        self.assertEqual(rc.get_schedule().max_running_requests, 1)
                        graph = rc.get_exec().graph.cuda_graph_config
                        self.assertEqual(graph.decode.backend, "disabled")
                        self.assertEqual(graph.prefill.backend, "disabled")
                        self.assertIsNot(
                            scheduler.attention.ATTN_TP_CONTEXT, scheduler.original
                        )
                        self.assertEqual(BufferState._global_dp_buffer_len, iteration)
                        BufferState.set_dp_buffer_len(1, 1, False, None, None)
                    self.assertIs(rc.get_context(), source)
                    self.assertIs(ps._WORLD, source.parallel.world_group)
                    self.assertIs(ps._TP, source.parallel.tp_group)
                    self.assertIs(
                        scheduler.attention.ATTN_TP_CONTEXT, scheduler.original
                    )
                    self.assertIs(BufferState._global_num_tokens_gpu, original_tokens)
                ps.init_model_parallel_group.assert_called_once_with(
                    [[0, 1], [2, 3]],
                    local_rank=rank + 4,
                    backend="hccl",
                    group_name="qwen4_tp2",
                    use_pynccl=False,
                    use_custom_allreduce=False,
                )
                scheduler.dp.initialize_dp_attention.assert_called_once_with(
                    binding.server_args
                )
                scheduler.moe.initialize_moe_config.assert_called_once_with()

    def test_failure_restores_owner_and_releases_guard(self):
        with engine(3) as scheduler:
            binding = build_tp2_context(scheduler)
            with self.assertRaisesRegex(ValueError, "forward failed"):
                with binding.activate():
                    with self.assertRaisesRegex(RuntimeError, "Overlapping"):
                        with binding.activate():
                            self.fail("Nested activation succeeded")
                    BufferState.set_dp_buffer_len(99, 1, False, None, None)
                    raise ValueError("forward failed")
            self.assertIs(rc.get_context(), scheduler.context)
            self.assertIs(scheduler.ps._WORLD, rc.get_parallel().world_group)
            self.assertIs(scheduler.ps._MOE_TP, rc.get_parallel().moe_tp_group)
            self.assertIs(scheduler.ps._ATTN_TP, rc.get_parallel().attn_tp_group)
            self.assertIs(scheduler.attention.ATTN_TP_CONTEXT, scheduler.original)
            self.assertEqual(BufferState._global_dp_buffer_len, 8)
            with binding.activate():
                self.assertEqual(rc.get_parallel().tp_rank, 1)

    def test_failure_before_collective_group_creation(self):
        for peer in (False, True):
            with self.subTest(peer=peer), engine(2, reject_peer=peer) as scheduler:
                if not peer:
                    scheduler.context.parallel.moe_ep_group.ranks = [0]
                with self.assertRaisesRegex(RuntimeError, "preflight failed"):
                    build_tp2_context(scheduler)
                scheduler.ps.init_model_parallel_group.assert_not_called()
                self.assertIs(rc.get_context(), scheduler.context)


if __name__ == "__main__":
    unittest.main()
