"""Bounded teacher forcing for Qwen4 decode diagnostics. No executable payloads."""

import torch

REPLAY_KEY = "qwen4_replay_prefix"


def validate_replay(params, *, enabled, standalone, vocab_size, budget):
    """Validate normalized SamplingParams before sending them to the scheduler."""
    if not enabled:
        raise ValueError("qwen4_replay_prefix requires SGLANG_ENABLE_QWEN4_REPLAY=1")
    if not standalone:
        raise ValueError(
            "Qwen4 replay requires a standalone Qwen4 text request with "
            "--disable-overlap-schedule, no speculation, truncation or custom processors"
        )
    prefix = params.custom_params[REPLAY_KEY]
    if (
        type(prefix) is not list
        or not 1 <= len(prefix) <= 256
        or any(type(t) is not int or not 0 <= t < vocab_size for t in prefix)
    ):
        raise ValueError("qwen4_replay_prefix requires 1..256 in-vocabulary token IDs")
    if (
        type(params.max_new_tokens) is not int
        or not len(prefix) <= params.max_new_tokens <= budget
    ):
        raise ValueError("Replay must fit max_new_tokens and the remaining context")
    validate_greedy(params)


def validate_greedy(params):
    # SamplingParams maps temperature=0 to top_k=1 and temperature=1.
    if (
        len(params.custom_params) != 1
        or params.top_k != 1
        or params.temperature != 1
        or params.top_p != 1
        or params.min_p != 0
        or params.n != 1
        or params.beam_width not in (None, 1)
        or params.ignore_eos is not True
        or params.min_new_tokens != 0
        or params.frequency_penalty != 0
        or params.presence_penalty != 0
        or params.repetition_penalty != 1
        or params.logit_bias
        or params.stop_strs
        or params.stop_token_ids
        or params.stop_regex_strs
        or params.json_schema
        or params.ebnf
        or params.regex
        or params.structural_tag
        or params.watermark
    ):
        raise ValueError(
            "Qwen4 diagnostics require unconstrained greedy n=1, ignore_eos=true"
        )


def replay_rows(reqs, device):
    """Use committed outputs as cursor, including after chunking or row reordering."""
    rows, tokens = [], []
    for row, req in enumerate(reqs):
        custom = req.sampling_params.custom_params
        if custom and REPLAY_KEY in custom:
            prefix = custom[REPLAY_KEY]
            cursor = len(req.output_ids)
            if cursor < len(prefix):
                rows.append(row)
                tokens.append(prefix[cursor])
    if rows:
        return torch.tensor([rows, tokens], dtype=torch.long, device=device)
    return None


def apply_replay(replay, next_ids, logprobs, original_rows):
    """Override selections without making forced tokens artificially certain."""
    rows, tokens = replay
    next_ids.index_copy_(0, rows, tokens.to(next_ids.dtype))
    if original_rows is not None:
        logprobs.index_copy_(0, rows, original_rows.to(logprobs.dtype))
