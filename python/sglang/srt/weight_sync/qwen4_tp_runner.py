"""One resident Qwen4 TP2 layout inside an already initialized TP4 scheduler.

The caller owns the TP2 runtime binding and the exclusive weight transaction.
Build once while preparing the binding, then transfer *all* parameters before
the first forward. No scheduler, engine or distributed runtime is started here.
"""

from __future__ import annotations

from array import array

import torch


def _restore_static_buffers(source, target):
    """Undo dummy initialization of persistent, replicated floating buffers.

    DummyModelLoader randomizes floating tensors in state_dict(), not just
    parameters. The transfer restores the PLE checkpoint buffers and refreshes
    parameter-derived caches. Keep nonpersistent, layout-specific caches (e.g.
    RoPE) as constructed by the TP2 model.
    """
    from .qwen4_snapshot import _parameters

    transferred = _parameters(target)
    persistent = target.state_dict().keys()
    buffers = dict(source.named_buffers())
    for name, buf in target.named_buffers():
        if name in transferred or name not in persistent or not buf.is_floating_point():
            continue
        ref = buffers.get(name)
        if ref is None or ref.shape != buf.shape or ref.dtype != buf.dtype:
            raise ValueError(f"Unsupported TP2 static buffer layout: {name}")
        buf.copy_(ref)


def _prompt_batch(runner, ids, max_new_tokens):
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.scheduler_components.post_capture_transient import (
        _ProbeTreeCache,
    )
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    req = Req(
        rid="qwen4-tp2",
        origin_input_text="",
        origin_input_ids=array("q", ids),
        sampling_params=SamplingParams(
            temperature=0, max_new_tokens=max_new_tokens, ignore_eos=True
        ),
    )
    req.full_untruncated_fill_ids = req.origin_input_ids
    req.logprob_start_len = -1
    req.extend_end = len(ids)
    # Allocation-only, just like the scheduler's transient measurement. The
    # hybrid request pool still owns GDN, PLE short-conv and n-gram slots.
    pools = dict(
        req_to_token_pool=runner.req_to_token_pool,
        token_to_kv_pool_allocator=runner.token_to_kv_pool_allocator,
    )
    batch = ScheduleBatch.init_new(
        reqs=[req],
        tree_cache=_ProbeTreeCache(
            page_size=runner.page_size, device=runner.device, **pools
        ),
        model_config=runner.model_config,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        **pools,
    )
    batch.prepare_for_extend()
    runner.sampling_params_pool.write(batch.reqs)
    return batch


def _forward(runner, batch, *, decode_replays=None):
    from sglang.srt.managers.scheduler_components.post_capture_transient import (
        _prepare_launch,
    )
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

    runner.ngram_embedding_manager.prepare_for_forward(batch, chunked_req=None)
    _prepare_launch(batch, runner)
    if batch.input_ids is None and batch.prefill_input_ids_cpu is not None:
        batch.input_ids = batch.prefill_input_ids_cpu.to(
            batch.device, non_blocking=True
        )
        batch.prefill_input_ids_cpu = None
    forward_batch = ForwardBatch.init_new(
        batch, runner, return_hidden_states_before_norm=False
    )
    output = runner.forward(forward_batch)
    if decode_replays is not None:
        # ModelRunner._forward_raw sets this on the path that actually
        # executed the captured Decode graph, not from the configured flags.
        decode_replays.append(output.can_run_graph)
    return runner.sample(output.logits_output, forward_batch)


def _decode_backend(runner, group):
    graph = runner.decode_cuda_graph_runner
    backend = getattr(graph, "backend", None)
    if (
        graph is None
        or graph is runner.eager_runner
        or graph.model_runner is not runner
        or 1 not in graph.capture_bs
        or backend is None
        or backend._tp_group is not group
        or backend._pool is None
    ):
        raise RuntimeError(
            "Missing dedicated Qwen4 NPU Decode graph for batch size one"
        )
    return backend


class _TP2Runner:
    def __init__(self, runner, context):
        self._runner = runner
        self._context = context

    @property
    def runner(self):
        """Raw runner for an exclusive PD step inside the active TP2 binding."""
        return self._runner

    @property
    def model(self):
        return self._runner.model

    @torch.no_grad()
    def capture_decode(self, primary):
        """Capture once with real weights on the TP2 HCCL group and a private pool."""
        from sglang.srt.distributed.device_communicators import pynccl_allocator
        from sglang.srt.runtime_context import get_context, get_parallel

        if get_context() is not self._context or get_parallel().tp_size != 2:
            raise RuntimeError("Expected TP2 binding during graph capture")
        runner = self._runner
        if runner.decode_cuda_graph_runner is not None:
            raise RuntimeError("TP2 Decode graph was already initialized")
        parent = primary.decode_cuda_graph_runner.backend
        # The NPU backend keeps an instance-local pool but also publishes its
        # handle to the process-global allocator during capture.
        saved = pynccl_allocator._graph_pool_id
        try:
            with runner.model_context():
                runner.init_cuda_graphs()
                child = _decode_backend(runner, get_parallel().tp_group)
                if child._pool == parent._pool or child._tp_group is parent._tp_group:
                    raise RuntimeError("TP2 must own its NPU graph pool and HCCL group")
        finally:
            pynccl_allocator.set_graph_pool_id(saved)

    @torch.inference_mode()
    def generate(self, ids, max_new_tokens=4) -> list[int]:
        from sglang.srt.runtime_context import get_context

        if get_context() is not self._context:
            raise RuntimeError("Activate the TP2 binding before generation")
        runner = self._runner
        if not ids or type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("Expected a nonempty prompt and a positive token count")
        if len(ids) + max_new_tokens > min(
            runner.model_config.context_len, runner.max_total_num_tokens
        ):
            raise ValueError("TP2 request exceeds context or KV capacity")

        with runner.model_context():
            try:
                batch = _prompt_batch(runner, ids, max_new_tokens)
                next_ids = _forward(runner, batch)
                tokens = [next_ids.item()]
                for _ in range(1, max_new_tokens):
                    batch.input_ids = next_ids.to(torch.int64)
                    batch.prepare_for_decode()
                    next_ids = _forward(runner, batch)
                    tokens.append(next_ids.item())
                return tokens
            finally:
                # The scheduler's TP4 pools are never shared with this runner.
                runner.req_to_token_pool.clear()
                runner.token_to_kv_pool_allocator.clear()


@torch.no_grad()
def build_tp2_runner(scheduler, binding):
    """Build a dummy TP2 target once using the binding's existing parallel groups."""
    from sglang.srt.arg_groups.auto_kv_sizing import (
        decide_auto_kv_sizing,
        record_auto_kv_sizing,
    )
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.configs.model_execution import (
        ModelRole,
        model_role_scope,
        resolve_model_execution_configs,
    )
    from sglang.srt.distributed import bootstrap
    from sglang.srt.layers.offloader import set_offloader
    from sglang.srt.model_executor.cuda_graph_config import cuda_graph_fully_disabled
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.runtime_context import (
        get_context,
        get_device,
        get_memory,
        get_model,
        get_parallel,
        get_schedule,
        install_model_execution_configs,
    )

    from .qwen4_tp_context import _graph_requested

    primary = scheduler.tp_worker.model_runner
    graph = _graph_requested()
    if (
        get_context() is not binding.context
        or get_parallel().tp_size != 2
        or get_parallel().tp_rank != binding.rank
        or get_device().gpu_id != primary.gpu_id
    ):
        raise RuntimeError("Expected the active TP2 binding on the original device")
    if (
        get_model().load_format != "dummy"
        or get_model().weight_cache_mode != "off"
        or get_model().is_startup_weight_load_overlap
        or not get_memory().disable_radix_cache
        or (not graph and not cuda_graph_fully_disabled())
    ):
        raise ValueError("TP2 requires dummy loading without weight or prefix caching")

    args = binding.server_args
    config = ModelConfig.from_server_args(args)
    # Publishing the TP2 view bypasses the CLI memory hook. Record its own
    # resolved decision before the runner validates and allocates the KV pool.
    record_auto_kv_sizing(args, decide_auto_kv_sizing(args))
    # ModelRunner measures available memory but does not reinitialize HCCL.
    # Mamba SSU and GEMM kernels were selected by the host scheduler.
    bootstrap.init_layer_runtime(model_config=config)
    install_model_execution_configs(
        resolve_model_execution_configs({ModelRole.TARGET: config})
    )
    with model_role_scope(ModelRole.TARGET):
        try:
            runner = ModelRunner(
                model_config=config,
                mem_fraction_static=get_schedule().mem_fraction_static,
                gpu_id=primary.gpu_id,
                nccl_port=primary.dist_port,
                server_args=args,
            )
            _restore_static_buffers(primary.model, runner.model)
            runner.alloc_memory_pool()
            runner.init_attention_backends()
            # Do not warm up or capture a graph on randomized dummy weights.
            # The first verified TP4 -> TP2 transfer initializes both runners.
            if not graph:
                runner.init_cuda_graphs()
        finally:
            # Unlike most runner resources this singleton is process-wide.
            set_offloader(primary.offloader)
    return _TP2Runner(runner, binding.context)
