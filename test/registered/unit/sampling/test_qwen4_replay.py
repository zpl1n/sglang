"""CPU checks for opt-in Qwen4 teacher-forced decoding."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.sampling.qwen4_replay import (
    REPLAY_KEY,
    apply_replay,
    replay_rows,
    validate_replay,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def params(prefix, **changes):
    defaults = dict(
        custom_params={REPLAY_KEY: prefix},
        max_new_tokens=256,
        top_k=1,
        temperature=1,
        top_p=1,
        min_p=0,
        n=1,
        beam_width=None,
        ignore_eos=True,
        min_new_tokens=0,
        frequency_penalty=0,
        presence_penalty=0,
        repetition_penalty=1,
        logit_bias=None,
        stop_strs=[],
        stop_token_ids=None,
        stop_regex_strs=[],
        json_schema=None,
        ebnf=None,
        regex=None,
        structural_tag=None,
        watermark=None,
    )
    return SimpleNamespace(**(defaults | changes))


def check(p, *, enabled=True, standalone=True, budget=256):
    validate_replay(
        p, enabled=enabled, standalone=standalone, vocab_size=200000, budget=budget
    )


class TestQwen4Replay(unittest.TestCase):
    def test_bounds(self):
        check(params([199999], max_new_tokens=1), budget=1)
        check(params([0] * 256))
        for prefix in (None, 0, "1", [], [0] * 257, [True], [1.0], [-1], [200000]):
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                check(params(prefix))
        for limit in (None, True, 1, 2.5, 257):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                check(params([1, 2], max_new_tokens=limit))

    def test_restricted_mode(self):
        for options in (dict(enabled=False), dict(standalone=False), dict(budget=255)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                check(params([1]), **options)
        for change in (
            dict(top_k=2),
            dict(top_p=0.8),
            dict(n=2),
            dict(beam_width=2),
            dict(ignore_eos=False),
            dict(stop_token_ids={1}),
            dict(logit_bias={"1": 1}),
            dict(regex=".*"),
            dict(repetition_penalty=1.5),
            dict(custom_params={REPLAY_KEY: [1], "other": 1}),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check(params([1], **change))

    def test_committed_cursor_and_row_reordering(self):
        a = SimpleNamespace(sampling_params=params([2, 0]), output_ids=[])
        b = SimpleNamespace(sampling_params=params([1]), output_ids=[])
        c = SimpleNamespace(
            sampling_params=params([], custom_params=None), output_ids=[]
        )
        for _ in range(2):  # Uncommitted prefill chunks must not advance the cursor.
            replay = replay_rows([a, c, b], "cpu")
            self.assertEqual(replay.tolist(), [[0, 2], [2, 1]])
        a.output_ids.append(2)
        b.output_ids.append(1)
        replay = replay_rows([b, a, c], "cpu")
        self.assertEqual(replay.tolist(), [[1], [0]])
        ids = torch.tensor([1, 2, 2])
        apply_replay(replay, ids, None, None)
        self.assertEqual(ids.tolist(), [1, 0, 2])
        a.output_ids.append(0)
        self.assertIsNone(replay_rows([a, b, c], "cpu"))

    def test_forced_token_scores_preserve_full_distribution(self):
        replay = torch.tensor([[1], [2]])
        logits = torch.tensor([[2.0, -1.0, 0.0], [4.0, 1.0, -1.0]])
        full = logits.log_softmax(-1)
        for mixed in (False, True):
            ids = logits.argmax(-1).int()
            logprobs = full.clone()
            if mixed:  # A stochastic sampler may overwrite filtered rows.
                logprobs[0].fill_(-5)
                logprobs[1].fill_(-torch.inf)
            other_row = logprobs[0].clone()
            apply_replay(replay, ids, logprobs, full[1:] if mixed else None)
            self.assertEqual(ids.tolist(), [0, 2])
            torch.testing.assert_close(logprobs[0], other_row)
            torch.testing.assert_close(logprobs[1], full[1])
            self.assertLess(logprobs[1, ids[1]].item(), -5)


if __name__ == "__main__":
    unittest.main()
