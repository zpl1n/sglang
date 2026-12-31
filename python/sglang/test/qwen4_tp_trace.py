"""Process-local instrumentation for eager Qwen4 TP diagnostics.

Install only in an isolated test scheduler. The parent owns a private scratch
directory and switches modes between completed, single-request generations.
"""

import os
from collections import defaultdict
from pathlib import Path


def traced_scheduler(*args, **kwargs):
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.managers.scheduler import run_scheduler_process
    from sglang.srt.model_executor.model_runner import ModelRunner

    root = Path(os.environ["QWEN4_TRACE_DIR"])
    trace = Trace(root)
    forward = ModelRunner.forward
    reduce = GroupCoordinator.all_reduce

    def traced_forward(runner, forward_batch, *a, **kw):
        control = root / "active"
        if not control.exists():
            return forward(runner, forward_batch, *a, **kw)
        trace.start(runner, forward_batch, control.read_text().strip())
        try:
            out = forward(runner, forward_batch, *a, **kw)
            trace.finish()
            return out
        finally:
            trace.active = False
            trace.values.clear()

    def all_reduce(group, input_):
        if not trace.active or input_.is_cpu or group.world_size == 1:
            return reduce(group, input_)
        return trace.reduce(reduce, group, input_)

    ModelRunner.forward = traced_forward
    GroupCoordinator.all_reduce = all_reduce
    return run_scheduler_process(*args, **kwargs)


class Trace:
    def __init__(self, root):
        self.root = root
        self.active = False
        self.values = {}
        self.mode = ""
        self.label = None
        self.installed = False

    def start(self, runner, batch, label):
        from sglang.srt.runtime_context import get_parallel

        if not label or Path(label).name != label or label in (".", ".."):
            raise ValueError("Invalid trace label")
        self.rank = get_parallel().tp_rank
        if not self.installed:
            self.install(runner.model.model)
            self.installed = True
        self.step = self.step + 1 if self.label == label else 0
        self.label = label
        self.mode = label.split("-")[0]
        self.layer = -1
        self.calls = defaultdict(int)
        self.active = True
        if batch.input_ids is not None:
            self.put("input_ids", batch.input_ids)

    def put(self, key, x, all_ranks=False):
        if not self.active or (self.rank and not all_ranks):
            return
        if x is None:
            return
        if isinstance(x, tuple):
            x = x[0]
        name = f"{self.layer:02d}.{key}"
        if name not in self.values:
            self.values[name] = x.detach().clone()

    def reduce(self, orig, group, x):
        import torch

        n = self.calls[self.layer]
        self.calls[self.layer] += 1
        key = f"ar{n}"
        self.put(key + ".pre", x, True)
        if self.mode in ("reduce32", "both32") and x.dtype == torch.bfloat16:
            result = orig(group, x.float())
            x.copy_(result)
            result = x
        else:
            result = orig(group, x)
        self.put(key + ".post", result)
        return result

    def enter(self, index, kwargs):
        if self.active:
            self.layer = index
            self.tokens = kwargs["hidden_states"].shape[0]
            self.put("input", kwargs["hidden_states"])

    def bind_combine(self, hc, key):
        for name in ("combine", "combine_and_normalize"):
            old = getattr(hc, name)

            def wrapped(*a, _old=old, **kw):
                self.put(key, a[0] if a else kw.get("hidden_states"))
                return _old(*a, **kw)

            setattr(hc, name, wrapped)

    def on_core(self, module, args):
        if self.active:
            x = args[0]
            self.put("gdn_core", x.reshape(self.tokens, -1), True)

    def on_gate(self, module, args, output):
        if self.active and self.mode in ("router32", "both32"):
            import torch.nn.functional as F

            logits = F.linear(args[0].float(), module.weight.float())
            return logits, output[1]

    def on_topk(self, module, args, out):
        if self.active:
            self.put("router_in", args[0])
            self.put("router", args[1])
            self.put("ids", out.topk_ids)
            self.put("weights", out.topk_weights)

    def install(self, model):
        model.embed_tokens.register_forward_hook(
            lambda m, a, out: self.put("embedding", out)
        )
        for i, layer in enumerate(model.layers):
            layer.register_forward_pre_hook(
                lambda m, a, kw, idx=i: self.enter(idx, kw), with_kwargs=True
            )
            if layer.ple is not None:
                layer.ple.register_forward_hook(lambda m, a, out: self.put("ple", out))
            self.bind_combine(layer.attn_hyper_connection, "attn_out")
            self.bind_combine(layer.mlp_hyper_connection, "ffn_out")
            attn = getattr(layer, "linear_attn", None)
            if attn is not None:
                attn.register_forward_pre_hook(lambda m, a: self.put("attn_in", a[0]))
                attn.norm.register_forward_pre_hook(self.on_core)
                attn.out_proj.register_forward_pre_hook(
                    lambda m, a: self.put("pre_proj", a[0], True)
                )
            else:
                # QSA self_attention is a method. Its two projections are modules.
                layer.qkv_proj.register_forward_pre_hook(
                    lambda m, a: self.put("attn_in", a[0])
                )
                layer.o_proj.register_forward_pre_hook(
                    lambda m, a: self.put("pre_proj", a[0], True)
                )
            if hasattr(layer.mlp, "topk"):
                layer.mlp.gate.register_forward_hook(self.on_gate)
                layer.mlp.topk.register_forward_hook(self.on_topk)
            layer.register_forward_hook(lambda m, a, out: self.put("output", out))

    def finish(self):
        import torch

        data = {k: x.cpu() for k, x in self.values.items()}
        torch.save(data, self.root / f"{self.label}-{self.step}-{self.rank}.pt")
