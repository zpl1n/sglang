"""Check the Arch22 compressed-KV scale path against native CPU E4M3FN."""

import torch

from sglang.kernels.ops.quantization.fp4_fake_quant import (
    _round_e4m3_scale,
    fake_quant_compressed_kv,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def test_all_positive_e4m3_scales_and_rounding_boundaries():
    values = torch.arange(1, 127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    mid = (values[:-1] + values[1:]) * 0.5
    samples = torch.cat(
        (values, mid, mid.nextafter(values[:-1]), mid.nextafter(values[1:]))
    )
    expected = samples.to(torch.float8_e4m3fn).float()
    assert torch.equal(_round_e4m3_scale(samples), expected)


def test_kv_round_trip_preserves_zero_blocks_extremes_and_strides():
    generator = torch.Generator().manual_seed(17)
    for dtype in (torch.bfloat16, torch.float32):
        x = torch.randn(96, 128, generator=generator, dtype=dtype)[:, ::2]
        x[0].zero_()
        x[1].fill_(1e-7)
        x[2].fill_(8192)
        expected = fake_quant_compressed_kv(x)
        got = fake_quant_compressed_kv(x, emulate_e4m3=True)
        assert got.dtype == dtype
        assert torch.equal(got, expected)
