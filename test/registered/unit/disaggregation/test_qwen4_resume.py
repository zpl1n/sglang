"""CPU checks for the mixed-engine Qwen4 decode handoff."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.disaggregation import qwen4_resume as resume
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestQwen4Resume(unittest.TestCase):
    def setUp(self):
        self.req = Mock(
            owner_list=None,
            origin_input_ids=[10, 11, 12, 13, 41, 42],
            output_ids=[],
            to_finish=None,
            is_retracted=False,
            prefix_len=0,
            input_embeds=None,
            positional_embed_overrides=None,
            session=None,
            beam_group=None,
            grammar=None,
            multimodal_inputs=None,
            return_hidden_states=False,
            return_logprob=True,
            logprob_start_len=6,
            return_routed_experts=True,
            routed_experts_start_len=5,
            kv=SimpleNamespace(holds_kv=False, holds_mamba=False, is_kv_released=True),
            sampling_params=SimpleNamespace(
                max_new_tokens=3,
                top_k=1,
                presence_penalty=0,
                frequency_penalty=0,
                repetition_penalty=1,
            ),
            logprob=SimpleNamespace(top_logprobs_num=2, token_ids_logprob=None),
        )
        self.req.finished.return_value = False
        self.scheduler = sched = Mock(
            tp_size=2,
            disable_radix_cache=True,
            enable_priority_preemption=False,
            enable_hisparse=False,
            dllm_config=None,
            chunked_req=None,
            waiting_queue=IndexedReqList(ListKind.WAITING),
            running_reqs=KeyedReqList(ListKind.DECODING),
            req_to_token_pool=SimpleNamespace(
                device="cpu",
                req_to_token=torch.zeros((3, 64), dtype=torch.int32),
                state_sub_pool="mamba",
                req_index_to_mamba_index_mapping=torch.tensor([0, 1, 8]),
            ),
        )
        move([self.req], sched.waiting_queue)
        sched.spec_algorithm.is_none.return_value = True
        self.running = Mock()
        self.running.is_empty.return_value = True
        self.allocator = sched.token_to_kv_pool_allocator
        self.allocator.available_size.return_value = 8
        self.allocator.state_ids.return_value.ids.side_effect = lambda slot: slot + 7
        self.batch = SimpleNamespace(device="cpu", reqs=[self.req], return_logprob=True)
        self.storage = Mock()
        self.events = []
        self.storage.reset_new_rows.side_effect = lambda: self.events.append("reset")
        self.restore = Mock(side_effect=lambda *_: self.events.append("restore"))
        self.allocate = Mock(side_effect=self._allocate)
        self.release = Mock()
        self.vote = Mock()
        self.enterContext(
            patch.multiple(
                resume,
                ScheduleBatch=Mock(init_new=Mock(return_value=self.batch)),
                SamplingBatchInfo=SimpleNamespace,
                alloc_for_extend=self.allocate,
                kv_storage_of=Mock(return_value=self.storage),
                release_kv_cache=self.release,
                get_schedule=Mock(
                    return_value=SimpleNamespace(disable_overlap_schedule=True)
                ),
                get_parallel=Mock(return_value=SimpleNamespace(pp_size=1, dp_size=1)),
            )
        )
        self.enterContext(patch.object(resume.dist, "all_reduce", self.vote))

    def _allocate(self, batch):
        self.assertEqual(batch.seq_lens_cpu.tolist(), [5])
        self.assertEqual(batch.extend_num_tokens, 5)
        self.assertEqual(batch.forward_mode, ForwardMode.PREBUILT)
        kv = self.req.kv
        kv.holds_kv = kv.holds_mamba = kv.mamba_needs_clear = True
        kv.req_pool_idx = 2
        kv.is_kv_released = False
        return torch.tensor([4, 5, 6, 7, 12]), torch.tensor([2]), torch.tensor([2])

    def _admit(self):
        return resume.resume_for_decode(
            self.scheduler, self.running, self.req, self.restore
        )

    def test_pending_input_and_suffix_only(self):
        batch = self._admit()
        self.assertIs(batch, self.batch)
        self.scheduler.ngram_embedding_manager.prepare_for_forward.assert_called_once_with(
            batch, chunked_req=None
        )
        self.assertEqual(self.events, ["reset", "restore"])
        pool, ids, row, slot = self.restore.call_args.args
        self.assertIs(pool, self.allocator.get_kvcache())
        self.assertEqual(ids.tolist(), [4, 5, 6, 7, 12])
        self.assertEqual((row, slot.item()), (2, 15))
        self.assertFalse(self.req.kv.mamba_needs_clear)
        self.assertIsNone(self.req.kv.mamba_cow_src_index)
        self.assertEqual(self.req.cached_tokens, 5)
        self.assertEqual(self.req.origin_input_ids, [10, 11, 12, 13, 41, 42])
        self.assertEqual(self.req.output_ids, [])
        self.assertEqual(batch.seq_lens.tolist(), [5])
        self.assertEqual(batch.multimodal_inputs, [None])
        self.assertEqual(batch.orig_seq_lens.tolist(), [5])
        self.assertEqual(batch.top_logprobs_nums, [2])
        self.assertEqual(batch.token_ids_logprobs, [None])
        self.assertEqual(self.req.routed_experts_start_len, 5)
        relay = self.scheduler.future_map.stash_bonus_tokens
        relay.assert_called_once()
        self.assertEqual([t.tolist() for t in relay.call_args.args], [[2], [42]])
        self.assertEqual(list(self.scheduler.running_reqs), [self.req])
        self.assertFalse(self.scheduler.waiting_queue)
        self.assertEqual(self.vote.call_args.args[0].item(), 0)
        self.release.assert_not_called()

    def test_rank_local_failure(self):
        self.restore.side_effect = ValueError("bad transfer")
        with self.assertRaisesRegex(ValueError, "bad transfer"):
            self._admit()
        self.assertEqual(self.vote.call_args.args[0].item(), 1)
        self.scheduler.future_map.stash_bonus_tokens.assert_not_called()
        self._check_released()

    def test_peer_failure_after_local_restore(self):
        self.vote.side_effect = lambda flag, **_: flag.fill_(1)
        with self.assertRaisesRegex(RuntimeError, "another TP rank"):
            self._admit()
        self.scheduler.sampling_params_pool.admit.assert_called_once()
        self._check_released()

    def _check_released(self):
        self.release.assert_called_once_with(
            self.req, self.scheduler.tree_cache, checkpoint=False
        )
        self.scheduler.sampling_params_pool.release.assert_called_once_with(self.req)
        self.assertEqual(list(self.scheduler.waiting_queue), [self.req])
        self.assertFalse(self.scheduler.running_reqs)
        self.assertEqual(self.req.cached_tokens, 0)

    def test_partial_allocation_releases_row_and_state(self):
        def fail(batch):
            self.req.kv.holds_kv = self.req.kv.holds_mamba = True
            raise RuntimeError("no KV pages")

        self.allocate.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, "no KV pages"):
            self._admit()
        self.storage.release_state.assert_called_once_with("mamba", self.req)
        self.storage.release_row.assert_called_once_with(self.req)
        self.release.assert_not_called()
        self.restore.assert_not_called()

    def test_reject_before_allocation_still_votes(self):
        self.req.routed_experts_start_len = 4
        with self.assertRaisesRegex(ValueError, "expert rows"):
            self._admit()
        self.req.routed_experts_start_len = 5
        self.req.logprob_start_len = 0
        with self.assertRaisesRegex(ValueError, "suffix logprobs"):
            self._admit()
        self.req.logprob_start_len = 6
        self.allocator.available_size.return_value = 7
        with self.assertRaisesRegex(ValueError, "Insufficient KV"):
            self._admit()
        self.running.is_empty.return_value = False
        with self.assertRaisesRegex(ValueError, "idle engine"):
            self._admit()
        self.assertEqual(self.vote.call_count, 4)
        self.allocate.assert_not_called()
        self.restore.assert_not_called()
        self.release.assert_not_called()


if __name__ == "__main__":
    unittest.main()
