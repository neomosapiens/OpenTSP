"""Public SGLang 0.5.22 integration via sglang.srt.plugins and CompiledChip.

All sglang and torch imports remain lazy so compiler-only module imports never
pull in serving engine packages or ML frameworks.
"""

from contextlib import contextmanager
import logging
import os
from pathlib import Path
import sys
import threading

import numpy as np

logger = logging.getLogger(__name__)

_CLASSES_LOCK = threading.Lock()
_CACHED_CLASSES = None
_PLUGIN_REGISTERED = False


def _build_sglang_classes():
    global _CACHED_CLASSES
    with _CLASSES_LOCK:
        if _CACHED_CLASSES is not None:
            return _CACHED_CLASSES

        import torch
        from sglang.srt.configs.hybrid_arch import mambaish_config
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.layers.sampler import Sampler
        from sglang.srt.managers.tp_worker import TpModelWorker
        from sglang.srt.managers.utils import GenerationBatchResult
        from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertResult
        from sglang.srt.mem_cache.memory_pool import KVCache, ReqToTokenPool
        from sglang.srt.mem_cache.unified_cache.components.base import TreeComponent
        from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent
        from sglang.srt.model_executor.model_runner import ModelRunner
        from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig
        import importlib
        from sglang.srt.runtime_context import get_schedule

        _runtime_context = importlib.import_module("sglang.srt.runtime_context")
        for _ctx_symbol in ("get_device", "get_memory", "get_parallel"):
            if not hasattr(_runtime_context, _ctx_symbol):
                raise ImportError(
                    f"cannot import name {_ctx_symbol!r} from 'sglang.srt.runtime_context'"
                )

        from opentsp_adapters.compiled_chip import CompiledChip
        from opentsp_adapters.observer import HostDeviceLedger, HostExecutionGuard

        class _OpenTspDummyKVCache(KVCache):
            """Scheduler-facing KVCache stub; real KV storage lives inside OpenTSP ISS SRAM."""

            def __init__(self, size: int, page_size: int, dtype: torch.dtype, device: str, layers: int):
                self.size = int(size)
                self.page_size = int(page_size)
                self.dtype = dtype
                self.store_dtype = dtype
                self.device = device
                self.layer_num = int(layers)
                self.start_layer = 0
                self.end_layer = int(layers)
                self.mem_usage = 0
                self.cpu_offloading_chunk_size = 8192
                self.layer_transfer_counter = None
                self.enable_custom_mem_pool = False
                self.custom_mem_pool = None
                self.post_capture_active = False

            def get_key_buffer(self, layer_id: int):
                raise RuntimeError("OpenTSP manages KV cache buffers inside ISS SRAM")

            def get_value_buffer(self, layer_id: int):
                raise RuntimeError("OpenTSP manages KV cache buffers inside ISS SRAM")

            def get_kv_buffer(self, layer_id: int):
                raise RuntimeError("OpenTSP manages KV cache buffers inside ISS SRAM")

            def set_kv_buffer(self, layer, loc, cache_k, cache_v):
                raise RuntimeError("OpenTSP manages KV cache buffers inside ISS SRAM")

            def get_kv_size_bytes(self):
                return 0, 0

        class _OpenTspDummyModel:
            @staticmethod
            def forward():
                pass

        class _OpenTspAuxiliaryStatePool:
            """Index-addressable auxiliary sequence-state snapshot pool for SGLang hybrid radix trees."""

            def __init__(self, size: int, device: str):
                self.size = max(1, int(size))
                self.device = device
                self.mamba_cache = None
                self.mem_usage = 0
                self.replayssm_write_pos = None
                self.replayssm_spec_write_pos = None
                self._snapshots = {}
                self._alloc_iter = None
                self.clear()

            def _tensor(self, indices):
                return torch.as_tensor(indices, dtype=torch.int64, device=self.device).view(-1)

            def available_size(self) -> int:
                return int(self.free_slots.numel())

            def schedulable_available_size(self) -> int:
                return self.available_size()

            def alloc_group_begin(self, num_reqs: int) -> None:
                self._alloc_iter = None
                if num_reqs > 0:
                    slots = self._do_alloc(num_reqs)
                    if slots is not None:
                        self._alloc_iter = iter(slots.split(1))

            def alloc_group_end(self) -> None:
                if self._alloc_iter is not None:
                    rem = list(self._alloc_iter)
                    if rem:
                        self.free(torch.cat(rem))
                self._alloc_iter = None

            def alloc(self, need_size: int):
                if self._alloc_iter is not None and need_size == 1:
                    slot = next(self._alloc_iter, None)
                    if slot is not None:
                        return slot
                return self._do_alloc(need_size)

            def _do_alloc(self, need_size: int):
                if need_size > self.available_size():
                    return None
                slots = self.free_slots[:need_size].clone()
                self.free_slots = self.free_slots[need_size:]
                for s in slots.tolist():
                    self._snapshots.pop(int(s), None)
                return slots

            def free(self, indices) -> None:
                if indices is None:
                    return
                idx = self._tensor(indices)
                if idx.numel() == 0:
                    return
                for s in idx.tolist():
                    self._snapshots.pop(int(s), None)
                self.free_slots = torch.cat([self.free_slots, idx])

            def clear(self) -> None:
                self._alloc_iter = None
                self.free_slots = torch.arange(1, self.size + 1, dtype=torch.int64, device=self.device)
                self._snapshots.clear()

            def copy_from(self, src, dst) -> None:
                src_i = self._tensor(src)
                dst_i = self._tensor(dst)
                for s, d in zip(src_i.tolist(), dst_i.tolist()):
                    snap = self._snapshots.get(int(s))
                    if snap is None:
                        self._snapshots.pop(int(d), None)
                    else:
                        self._snapshots[int(d)] = {k: v.copy() for k, v in snap.items()}

            def fork_from(self, src):
                src_i = self._tensor(src)
                dst = self.alloc(src_i.numel())
                if dst is None:
                    return None
                self.copy_from(src_i, dst)
                return dst

            def has_snapshot(self, index) -> bool:
                return int(self._tensor(index).item()) in self._snapshots

        class _OpenTspReqToTokenPool(ReqToTokenPool):
            """Tell the chip when SGLang is done with a request, or takes it out of the running set."""

            release_requests = None

            def free(self, req):
                super().free(req)
                self.release_requests([req.rid])

        class OpenTspAuxiliaryStateReqToTokenPool(_OpenTspReqToTokenPool):
            """Req-to-token pool carrying OpenTSP auxiliary state indices without mlx."""

            def __init__(self, *, size: int, max_context_len: int, device: str,
                         enable_memory_saver: bool, auxiliary_state_size: int):
                super().__init__(
                    size=size, max_context_len=max_context_len, device=device,
                    enable_memory_saver=enable_memory_saver,
                )
                self.mamba_pool = _OpenTspAuxiliaryStatePool(size=auxiliary_state_size, device=device)
                self.mamba_allocator = self.mamba_pool
                self.auxiliary_state_pool = self.mamba_pool
                self.enable_mamba_extra_buffer = True
                self.enable_mamba_extra_buffer_lazy = False
                self.mamba_ping_pong_track_buffer_size = 2
                self.mamba_initial_tracking_slots = 2
                self.req_index_to_mamba_index_mapping = torch.zeros(
                    self._alloc_size, dtype=torch.int32, device=device
                )
                self.req_index_to_auxiliary_state_index_mapping = self.req_index_to_mamba_index_mapping
                self.req_index_to_mamba_ping_pong_track_buffer_mapping = torch.zeros(
                    (self._alloc_size, 2), dtype=torch.int64, device=device
                )

            def _alloc_ping_pong_buffer(self, req):
                slots = self.mamba_allocator.alloc(2)
                assert slots is not None, "Not enough OpenTSP auxiliary ping-pong slots"
                req.kv.mamba_ping_pong_track_buffer = slots.clone()
                req.kv.mamba_prev_track_seqlen = None
                req.kv.mamba_next_track_idx = 0
                req.kv.mamba_last_track_idx = self.get_mamba_ping_pong_other_idx(0)

            def alloc(self, reqs):
                select_index = super().alloc(reqs)
                if select_index is None:
                    return None
                aux_indices = []
                pp_buffers = []
                for req in reqs:
                    if req.kv.holds_mamba:
                        mid = req.kv.mamba_pool_idx
                    else:
                        allocated = self.auxiliary_state_pool.alloc(1)
                        assert allocated is not None, "Not enough OpenTSP auxiliary state slots"
                        mid = allocated[0]
                        req.kv.mamba_pool_idx = mid
                    aux_indices.append(mid.to(dtype=torch.int32))
                    if req.kv.mamba_ping_pong_track_buffer is None:
                        self._alloc_ping_pong_buffer(req)
                    pp_buffers.append(req.kv.mamba_ping_pong_track_buffer)
                self.req_index_to_mamba_index_mapping[select_index] = torch.stack(aux_indices)
                self.req_index_to_mamba_ping_pong_track_buffer_mapping[select_index] = torch.stack(pp_buffers)
                return select_index

            def get_auxiliary_state_indices(self, req_indices):
                return self.req_index_to_mamba_index_mapping[req_indices]

            def get_mamba_indices(self, req_indices):
                return self.get_auxiliary_state_indices(req_indices)

            def get_mamba_ping_pong_other_idx(self, mamba_next_track_idx: int) -> int:
                return 1 - int(mamba_next_track_idx)

            def free_mamba_cache(self, req, mamba_ping_pong_track_buffer_to_keep=None):
                if req.kv.holds_mamba:
                    self.auxiliary_state_pool.free(req.kv.mamba_pool_idx.unsqueeze(0))
                    req.kv.mamba_pool_idx = None
                track_buf = req.kv.mamba_ping_pong_track_buffer
                if track_buf is not None:
                    if mamba_ping_pong_track_buffer_to_keep is None:
                        self.auxiliary_state_pool.free(track_buf)
                    else:
                        idx_to_free = 1 - int(mamba_ping_pong_track_buffer_to_keep)
                        self.auxiliary_state_pool.free(track_buf[idx_to_free : idx_to_free + 1])
                    req.kv.mamba_ping_pong_track_buffer = None
                    req.kv.mamba_next_track_idx = None
                    req.kv.mamba_last_track_idx = None

            def free_auxiliary_state_cache(self, req, track_buffer_to_keep=None):
                self.free_mamba_cache(req, mamba_ping_pong_track_buffer_to_keep=track_buffer_to_keep)

            def clear(self):
                super().clear()
                self.auxiliary_state_pool.clear()
                self.req_index_to_mamba_index_mapping.zero_()
                self.req_index_to_mamba_ping_pong_track_buffer_mapping.zero_()

        class OpenTspAuxiliaryStateComponent(MambaComponent):
            """UnifiedRadixCache MAMBA component managing OpenTSP hybrid state slots."""

            def __init__(self, cache, params):
                TreeComponent.__init__(self, cache, params)
                self.enable_mamba_extra_buffer = bool(params.enable_mamba_extra_buffer)
                self.mamba_cache_chunk_size = 16
                self.mamba_checkpoint_grid = 16
                self.mamba_max_states_per_path = -1
                self._mamba_pool_host = None

            @staticmethod
            def _tracked_value(req):
                track_buf = req.kv.mamba_ping_pong_track_buffer
                track_len = req.kv.mamba_last_track_seqlen
                track_idx = req.kv.mamba_last_track_idx
                if track_buf is not None and track_len is not None:
                    slot_i = 0 if track_idx is None else int(track_idx)
                    return track_buf[slot_i].unsqueeze(-1).clone(), True
                if not req.kv.holds_mamba:
                    return None, False
                return req.kv.mamba_pool_idx.unsqueeze(-1).clone(), False

            def prepare_for_caching_req(self, req, insert_params, token_ids_len: int, is_finished: bool):
                aux_val, uses_track = self._tracked_value(req)
                setattr(insert_params, "opentsp_uses_track_slot", uses_track)
                if aux_val is None:
                    return 0 if is_finished else None
                cache_len = req.kv.mamba_last_track_seqlen if not is_finished else token_ids_len
                if cache_len is None:
                    cache_len = token_ids_len
                if is_finished:
                    insert_params.mamba_value = aux_val
                else:
                    forked = self.cache.req_to_token_pool.auxiliary_state_pool.fork_from(aux_val)
                    if forked is None:
                        self.cache.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))
                        forked = self.cache.req_to_token_pool.auxiliary_state_pool.fork_from(aux_val)
                    insert_params.mamba_value = forked
                return cache_len

            def cleanup_after_caching_req(self, req, is_finished: bool, insert_result: InsertResult | None = None,
                                          insert_params=None):
                if not is_finished:
                    if (insert_params is not None and insert_params.mamba_value is not None
                            and (insert_result is None or insert_result.mamba_exist)):
                        self.cache.req_to_token_pool.auxiliary_state_pool.free(insert_params.mamba_value)
                    req.kv.mamba_last_track_seqlen = None
                    return
                uses_track = bool(getattr(insert_params, "opentsp_uses_track_slot", False))
                exist = insert_result.mamba_exist if insert_result is not None else True
                if exist:
                    self.cache.req_to_token_pool.free_mamba_cache(req)
                elif uses_track:
                    self.cache.req_to_token_pool.free_mamba_cache(req, req.kv.mamba_last_track_idx)
                else:
                    req.kv.mamba_pool_idx = None
                req.kv.mamba_last_track_seqlen = None

        class _OpenTspPagedAllocator(PagedTokenToKVPoolAllocator):
            """Synchronize SGLang page eviction/frees with CompiledChip zero_blocks."""

            def __init__(self, chip, *args, **kwargs):
                self._chip = chip
                super().__init__(*args, **kwargs)

            def free(self, free_index):
                pages = set()
                if free_index is not None:
                    vals = free_index.detach().cpu().tolist() if hasattr(free_index, "tolist") else list(free_index)
                    for slot in vals:
                        blk = int(slot) // 16
                        if 0 < blk < self._chip.info.num_blocks:
                            pages.add(blk)
                super().free(free_index)
                if pages:
                    self._chip.zero_blocks(sorted(pages))

        class _OpenTspModelRunner(ModelRunner):
            canary_manager = None
            prefill_aware_swa = False
            mtp_draft_device_pools = ()
            mtp_draft_mamba_pools = ()

            def __init__(self, *args, chip: CompiledChip, **kwargs):
                self._chip = chip
                super().__init__(*args, **kwargs)

            @property
            def preloaded_weights_bytes(self) -> int:
                return 0

            @property
            def logical_max_total_num_tokens(self) -> int:
                return self.req_to_token_pool.schedulable_available_size() if hasattr(self.req_to_token_pool, "schedulable_available_size") else self.max_total_num_tokens

            @property
            def effective_logical_max_total_num_tokens(self) -> int:
                return self.max_total_num_tokens

            def prewarm_sampling(self):
                pass

            def load_model(self):
                self.model = _OpenTspDummyModel()
                self.sliding_window_size = None
                self.dtype = torch.float32
                self.kv_cache_dtype = torch.float32
                self.weight_load_mem_usage = 0

            def initialize(self, max_total_num_tokens=None):
                self.device = "cpu"
                self.forward_stream = torch.cpu.Stream(priority=0)
                self.sampler = None
                self.load_model()
                info = self._chip.info
                self.max_total_num_tokens = (info.num_blocks - 1) * 16
                self.max_running_requests = int(self._chip._rows)
                self.is_hybrid_swa = False
                self.memory_pool_config = MemoryPoolConfig(
                    size=self.max_total_num_tokens,
                    dtype=torch.float32,
                    page_size=16,
                ) if _accepts_mp_config(MemoryPoolConfig) else _make_mp_config(MemoryPoolConfig, self.max_total_num_tokens)

                if mambaish_config(self.model_config) is not None:
                    aux_size = max(32, self.max_running_requests * 8)
                    self.req_to_token_pool = OpenTspAuxiliaryStateReqToTokenPool(
                        size=self.max_running_requests,
                        max_context_len=self.model_config.context_len,
                        device="cpu",
                        enable_memory_saver=False,
                        auxiliary_state_size=aux_size,
                    )
                else:
                    self.req_to_token_pool = _OpenTspReqToTokenPool(
                        size=self.max_running_requests,
                        max_context_len=self.model_config.context_len,
                        device="cpu",
                        enable_memory_saver=False,
                    )

                self.req_to_token_pool.release_requests = self._chip.release_requests

                dummy_kv = _OpenTspDummyKVCache(
                    size=self.max_total_num_tokens,
                    page_size=16,
                    dtype=torch.float32,
                    device="cpu",
                    layers=info.layers,
                )
                self.token_to_kv_pool = dummy_kv
                self.token_to_kv_pool_allocator = _OpenTspPagedAllocator(
                    self._chip,
                    self.max_total_num_tokens,
                    16,
                    torch.float32,
                    "cpu",
                    dummy_kv,
                    False,
                )
                self.decode_cuda_graph_runner = None
                self.attn_backend = None
                if hasattr(self, "init_ngram_embedding_manager"):
                    self.init_ngram_embedding_manager()

            def init_memory_pool(self, *args, **kwargs):
                pass

            def alloc_memory_pool(self, *args, **kwargs):
                pass

        class OpenTspTpModelWorker(TpModelWorker):
            """SGLang 0.5.22 TpModelWorker driving real OpenTSP ISS via CompiledChip."""

            _sampler = None

            def _init_model_runner(self):
                bundle = os.environ["OPENTSP_SGLANG_BUNDLE"]
                model_dir = os.environ.get("OPENTSP_SGLANG_MODEL") or self.server_args.model_path
                ledger = HostDeviceLedger.from_env()
                self._chip = CompiledChip(bundle, model_dir, observer=ledger)
                self._chip.load_model(str(model_dir))
                self._chip._engine_name = "sglang"
                self._model_runner = _OpenTspModelRunner(
                    model_config=self.model_config,
                    mem_fraction_static=get_schedule().mem_fraction_static,
                    gpu_id=self.gpu_id,
                    nccl_port=self.nccl_port,
                    server_args=self.server_args,
                    is_draft_worker=self.is_draft_worker,
                    req_to_token_pool=self.req_to_token_pool,
                    token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                    memory_pool_config=self.memory_pool_config,
                    chip=self._chip,
                )

            def get_pad_input_ids_func(self):
                return None

            def alloc_memory_pool(self, memory_pool_config=None):
                pass

            def init_attention_backends(self):
                self._model_runner.attn_backend = None

            def init_cuda_graphs(self):
                pass

            def prepare_for_kv_cache_release(self, req):
                pass

            def get_worker_info(self):
                info = self._chip.info
                cap = (info.num_blocks - 1) * 16
                usable = usable_context(info)
                if self.model_config.context_len > usable:
                    logger.warning("SGLang serves %d tokens for each request, not the %d of the model: start it with "
                                   "context_length=%d", usable, self.model_config.context_len, usable)
                # SGLang allows max_req_len - prompt - 1 new tokens. The last one is never fed back, so a request can fill
                # the context.
                max_in_len = min(self.model_config.context_len, usable)
                max_req_len = max_in_len + 1
                return (
                    cap,
                    get_schedule().max_prefill_tokens or max(16, self._chip._rows),
                    int(self._chip._rows),
                    get_schedule().max_queued_requests,
                    max_req_len,
                    max_in_len,
                    self.random_seed,
                    self.device,
                    self._model_runner.forward_stream,
                    self._model_runner.req_to_token_pool.size,
                    self._model_runner.req_to_token_pool.max_context_len,
                    self._model_runner.token_to_kv_pool.size,
                )

            def _req_block_table(self, req, total_len: int) -> list[int]:
                row = self._model_runner.req_to_token_pool.req_to_token[req.kv.req_pool_idx, :total_len]
                slots = row.detach().cpu().tolist()
                blocks = []
                for pos in range(0, len(slots), 16):
                    blocks.append(int(slots[pos]) // 16)
                return blocks

            def _sample(self, batch, logits_output, positions):
                """Let SGLang's own sampler apply every request's sampling settings to the device's logits."""
                if self._sampler is None:
                    self._sampler = Sampler()
                info = batch.sampling_info
                # ForwardBatch.init_new does this in SGLang's own worker.
                info.grammars = [req.grammar for req in batch.reqs] if batch.has_grammar else None
                info.update_regex_vocab_mask()
                info.apply_logits_bias(logits_output.next_token_logits)
                info.grammar_mask = None
                rows = len(positions)
                return self._sampler(
                    logits_output, info, batch.return_logprob,
                    batch.top_logprobs_nums or [0] * rows, batch.token_ids_logprobs or [None] * rows,
                    torch.tensor(positions, dtype=torch.int64))

            def forward_batch_generation(self, batch, forward_batch=None, pp_proxy_tensors=None,
                                         is_verify: bool = False, skip_attn_backend_init=None,
                                         *, capture_hidden_mode=None):
                if batch is None or batch.forward_mode.is_idle():
                    return GenerationBatchResult(
                        logits_output=LogitsProcessorOutput(next_token_logits=None),
                        can_run_cuda_graph=False,
                    )

                from opentsp_vllm.contracts import PlanRequest

                reqs = list(batch.reqs)
                is_extend = batch.forward_mode.is_extend()
                extend_lens = list(batch.extend_lens) if is_extend and batch.extend_lens is not None else [1] * len(reqs)
                plan_reqs = []
                needs_output = {}

                for req, sched_n in zip(reqs, extend_lens, strict=True):
                    if is_extend:
                        total_len = int(req.extend_end)
                        num_computed = int(req.prefix_len)
                        end_full = len(req.full_untruncated_fill_ids)
                        want_tok = bool(req.extend_end >= end_full)
                        tokens = list(req.get_fill_ids()) if want_tok else list(req.full_untruncated_fill_ids)
                    else:
                        tokens = list(req.origin_input_ids) + list(req.output_ids)
                        total_len = len(tokens)
                        num_computed = total_len - 1
                        sched_n = 1
                        want_tok = True
                    needs_output[req.rid] = want_tok
                    blocks = self._req_block_table(req, total_len)
                    plan_reqs.append(PlanRequest(req.rid, tokens, blocks, num_computed, int(sched_n)))

                # Execute across compiled row capacity waves if scheduler emitted more tokens than rows.
                greedy_mode = self._chip.info.output_mode == "greedy_id"
                req_tokens = {}
                req_logits = {}

                guard_ctx = (
                    HostExecutionGuard(
                        ledger=self._chip._ledger,
                        strict_math=True,
                        disallow_model_helpers=True,
                        disallow_undeclared_reads=True,
                    )
                    if (os.environ.get("OPENTSP_HOST_GUARD") == "1"
                        or os.environ.get("OPENTSP_SGLANG_STRICT_GUARD") == "1"
                        or os.environ.get("OPENTSP_STRICT_STEP_GUARD") == "1")
                    else _null_ctx()
                )
                with guard_ctx:
                    step_waves = _chunk_plan_requests(plan_reqs, self._chip._rows)
                    for wave in step_waves:
                        plan = self._chip.plan_step(wave)
                        res = self._chip.step(plan)
                        for idx, rid in enumerate(plan.logit_req_ids):
                            if greedy_mode:
                                req_tokens[rid] = int(res.sampled_token_ids[idx])
                            else:
                                row_logits = res.logits[idx]
                                req_logits[rid] = row_logits

                if greedy_mode:
                    next_token_ids = torch.tensor([req_tokens.get(r.rid, 0) for r in reqs], dtype=torch.long)
                    logits_output = LogitsProcessorOutput(next_token_logits=None)
                else:
                    # A row that is still being prefilled has no logits, and SGLang ignores its token.
                    empty = np.zeros(self._chip.info.vocab, np.float32)
                    stacked = np.stack([req_logits.get(r.rid, empty) for r in reqs]).astype(np.float32)
                    logits_output = LogitsProcessorOutput(next_token_logits=torch.from_numpy(stacked))
                    next_token_ids = self._sample(batch, logits_output, [
                        req.num_computed + req.num_scheduled - 1 for req in plan_reqs])
                return GenerationBatchResult(
                    logits_output=logits_output,
                    next_token_ids=next_token_ids,
                    can_run_cuda_graph=False,
                )

            def __del__(self):
                chip = getattr(self, "_chip", None)
                if chip is not None:
                    chip.close()

        _CACHED_CLASSES = (
            OpenTspTpModelWorker,
            OpenTspAuxiliaryStateComponent,
            OpenTspAuxiliaryStateReqToTokenPool,
        )
        return _CACHED_CLASSES


@contextmanager
def _null_ctx():
    yield


def _accepts_mp_config(cls) -> bool:
    import inspect
    try:
        sig = inspect.signature(cls)
        return "size" in sig.parameters
    except (TypeError, ValueError):
        return False


def _make_mp_config(cls, size: int):
    try:
        return cls()
    except Exception:
        from types import SimpleNamespace
        return SimpleNamespace(size=size)


def _chunk_plan_requests(plan_reqs, max_rows: int):
    from opentsp_vllm.contracts import PlanRequest

    waves = []
    cur = []
    cur_rows = 0
    for req in plan_reqs:
        pos = req.num_computed
        rem = req.num_scheduled
        while rem > 0:
            avail = max_rows - cur_rows
            if avail == 0:
                waves.append(cur)
                cur = []
                cur_rows = 0
                avail = max_rows
            take = min(rem, avail)
            cur.append(PlanRequest(req.req_id, req.token_ids, req.block_ids, pos, take))
            pos += take
            rem -= take
            cur_rows += take
            if cur_rows == max_rows:
                waves.append(cur)
                cur = []
                cur_rows = 0
    if cur:
        waves.append(cur)
    return waves


def unsupported_request(req, output_mode):
    """Why this backend cannot serve an SGLang request as asked, or None."""
    params = req.sampling_params
    absent = {
        "prompt logprobs": req.return_logprob and 0 <= req.logprob_start_len < len(req.origin_input_ids),
        "hidden states": req.return_hidden_states,
        "a sampling mask": req.return_sampling_mask,
        "input embeddings": req.input_embeds is not None or req.positional_embed_overrides is not None,
        "multimodal inputs": req.multimodal_inputs is not None,
        "LoRA adapters": req.lora_id is not None,
        "watermarking": params.watermark is not None,
        "beam search": params.beam_width is not None and params.beam_width > 1,
    }
    if output_mode == "greedy_id":
        # The program returns the most likely token and no logits, so nothing can change or report the choice.
        absent |= {
            "sampling (use temperature 0 or top_k 1)": params.top_k != 1,
            "logprobs": req.return_logprob,
            "frequency_penalty": params.frequency_penalty != 0,
            "presence_penalty": params.presence_penalty != 0,
            "repetition_penalty": params.repetition_penalty != 1,
            "min_new_tokens": params.min_new_tokens > 0,
            "logit_bias": bool(params.logit_bias),
            "constrained output": any(value is not None for value in (
                params.json_schema, params.regex, params.ebnf, params.structural_tag)),
            "custom logit processors": bool(req.custom_logit_processor),
        }
    names = [name for name, asked in absent.items() if asked]
    return f"the compiled OpenTSP program does not support {', '.join(names)}" if names else None


def register_plugin():
    """SGLang plugin entry point registered under sglang.srt.plugins."""
    global _PLUGIN_REGISTERED
    if _PLUGIN_REGISTERED:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    def _around_init_tp_worker(original_fn, self_sched, *args, **kwargs):
        if not os.environ.get("OPENTSP_SGLANG_BUNDLE"):
            return original_fn(self_sched, *args, **kwargs)
        worker_cls, _, _ = _build_sglang_classes()
        from sglang.srt.runtime_context import get_device

        self_sched.tp_worker = worker_cls(
            server_args=self_sched.server_args,
            gpu_id=get_device().gpu_id if hasattr(get_device(), "gpu_id") else 0,
            nccl_port=self_sched.nccl_port,
        )
        return None

    def _around_add_request_to_queue(original_fn, scheduler, req, *args, **kwargs):
        chip = getattr(scheduler.tp_worker, "_chip", None)
        if chip is None or req.finished_reason is not None or req.to_finish is not None:
            return original_fn(scheduler, req, *args, **kwargs)
        message = unsupported_request(req, chip.info.output_mode)
        if message is None:
            return original_fn(scheduler, req, *args, **kwargs)
        from http import HTTPStatus

        from sglang.srt.disaggregation.utils import prepare_abort

        # Only this request fails, before it holds anything.
        prepare_abort(req, message, status_code=HTTPStatus.BAD_REQUEST)
        scheduler.output_streamer.stream_output([req], req.return_logprob)
        return None

    def _around_create_tree_cache(original_fn, ctx, *args, **kwargs):
        if os.environ.get("OPENTSP_SGLANG_BUNDLE") and getattr(ctx, "is_hybrid_ssm", False):
            _, comp_cls, _ = _build_sglang_classes()
            from sglang.srt.mem_cache.unified_cache.components.base import ComponentType

            ctx.params.component_registry_override = {
                ComponentType.MAMBA: comp_cls,
            }
        return original_fn(ctx, *args, **kwargs)

    def _around_mamba_extra_buffer_support(original_fn, *args, **kwargs):
        if os.environ.get("OPENTSP_SGLANG_BUNDLE"):
            return True
        return original_fn(*args, **kwargs)

    def _around_mamba_chunk_size(original_fn, server_args, *args, **kwargs):
        if os.environ.get("OPENTSP_SGLANG_BUNDLE"):
            return 16
        return original_fn(server_args, *args, **kwargs)

    def _around_set_mamba_track_indices(original_fn, batch, track_positions=None, *args, **kwargs):
        if not os.environ.get("OPENTSP_SGLANG_BUNDLE"):
            return original_fn(batch, track_positions=track_positions, *args, **kwargs)
        import torch

        req_to_token_pool = batch.req_to_token_pool
        all_buffers = req_to_token_pool.req_index_to_mamba_ping_pong_track_buffer_mapping[batch.req_pool_indices]
        if track_positions is None:
            track_positions = [
                req.kv.mamba_next_track_idx if req.kv.mamba_next_track_idx is not None else 0
                for req in batch.reqs
            ]
        freed_rows = [i for i, req in enumerate(batch.reqs) if req.kv.mamba_next_track_idx is None]
        batch.mamba_track_buffer_indices = list(track_positions)
        idx = torch.tensor(track_positions, dtype=torch.int64, device=all_buffers.device).unsqueeze(1)
        batch.mamba_track_indices = torch.gather(all_buffers, 1, idx).squeeze(1).to(torch.int64)
        if freed_rows:
            batch.mamba_track_indices[freed_rows] = -1
        return None

    def _before_resolve_once(self_args, *args, **kwargs):
        if os.environ.get("OPENTSP_SGLANG_BUNDLE") and not hasattr(self_args, "_mamba_cache_chunk_size"):
            self_args._mamba_cache_chunk_size = 16
        return (self_args, *args), kwargs

    HookRegistry.register(
        "sglang.srt.server_args.ServerArgs.resolve_once",
        _before_resolve_once,
        HookType.BEFORE,
    )
    HookRegistry.register(
        "sglang.srt.managers.scheduler.Scheduler.init_tp_model_worker",
        _around_init_tp_worker,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.managers.scheduler.Scheduler._add_request_to_queue",
        _around_add_request_to_queue,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.mem_cache.registry.create_tree_cache",
        _around_create_tree_cache,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.arg_groups.mamba_hook._platform_supports_mamba_cache_extra_buffer",
        _around_mamba_extra_buffer_support,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.arg_groups.overrides.mamba_cache_chunk_size",
        _around_mamba_chunk_size,
        HookType.AROUND,
    )
    def _around_prepare_for_decode(original_fn, self_batch, *args, **kwargs):
        if not os.environ.get("OPENTSP_SGLANG_BUNDLE") or str(getattr(self_batch, "device", "")) != "cpu":
            return original_fn(self_batch, *args, **kwargs)
        import torch
        if torch.cuda.is_available():
            return original_fn(self_batch, *args, **kwargs)
        orig_pin = torch.Tensor.pin_memory
        torch.Tensor.pin_memory = lambda t, device=None: t
        try:
            return original_fn(self_batch, *args, **kwargs)
        finally:
            torch.Tensor.pin_memory = orig_pin

    HookRegistry.register(
        "sglang.srt.managers.schedule_batch.ScheduleBatch.prepare_for_decode",
        _around_prepare_for_decode,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.managers.schedule_batch.set_mamba_track_indices_from_reqs",
        _around_set_mamba_track_indices,
        HookType.AROUND,
    )
    HookRegistry.apply_hooks()
    _PLUGIN_REGISTERED = True


class OpenTspModelRunner:
    """Standalone SGLang adapter handle for PD state transfer and direct verification."""

    def __init__(self, chip):
        self.chip = chip

    @classmethod
    def standalone(cls, bundle, model_dir, *, observation_log=None):
        from opentsp_adapters.compiled_chip import CompiledChip
        from opentsp_adapters.observer import HostDeviceLedger

        ledger = HostDeviceLedger(observation_log) if observation_log else HostDeviceLedger.from_env()
        chip = CompiledChip(bundle, model_dir, observer=ledger)
        chip.load_model(str(model_dir))
        chip._engine_name = "sglang"
        return cls(chip)

    def prefill_and_export(self, req_id: str, prompt_ids: list[int], blocks=(1, 2)):
        from opentsp_vllm.contracts import PlanRequest

        toks = []
        pos = 0
        rem = len(prompt_ids)
        while rem > 0:
            take = min(rem, self.chip._rows)
            plan = self.chip.plan_step([PlanRequest(req_id, prompt_ids, list(blocks), pos, take)])
            res = self.chip.step(plan)
            pos += take
            rem -= take
            if rem == 0:
                tok = (int(res.sampled_token_ids[0]) if res.sampled_token_ids is not None
                       else int(np.argmax(res.logits[0])))
                toks.append(tok)
        return toks, self.chip.export_request_state(req_id)

    def import_and_register(self, req_id: str, payload: dict, dst_blocks=(3, 4)):
        self.chip.import_request_state(req_id, payload, list(dst_blocks))

    def decode_next(self, req_id: str, known_ids: list[int]):
        from opentsp_vllm.contracts import PlanRequest

        blocks = list(self.chip._req_state[req_id]["blocks"])
        pos = len(known_ids) - 1
        needed = pos // 16 + 1
        if len(blocks) < needed:
            used = set(blocks)
            extra = [b for b in range(1, self.chip.info.num_blocks) if b not in used]
            blocks.extend(extra[: needed - len(blocks)])
        plan = self.chip.plan_step([PlanRequest(req_id, known_ids, blocks, pos, 1)])
        res = self.chip.step(plan)
        return (int(res.sampled_token_ids[0]) if res.sampled_token_ids is not None
                else int(np.argmax(res.logits[0])))

    def close(self):
        self.chip.close()


def usable_context(info) -> int:
    """The tokens, prompt and answer, that SGLang can serve for one request.

    SGLang rounds the prompt up to a page and keeps one more page and a token free. It cuts the answer of a longer request
    without an error, so the slots beyond the context of the program must cover that."""
    context, slots = info.grid_c[0], (info.num_blocks - 1) * 16
    if slots <= 32:
        raise RuntimeError(f"SGLang needs more than 32 usable slots, and the program has {slots}: compile it with "
                           f"{context + 32 - slots} more slots to serve its context of {context} tokens")
    return min(context, slots - 32)


@contextmanager
def launch_sglang_engine(bundle, model_dir, *, observation_log=None, strict_host_guard: bool = False,
                         **engine_overrides):
    """Launch real sglang.Engine with OpenTSP ISS backend hooks in spawned Scheduler worker."""
    from sglang.srt.entrypoints.engine import Engine as SglEngine
    from sglang.srt.plugins import GENERAL_PLUGINS_GROUP, load_plugins_by_group
    from opentsp_adapters.compiled_chip import CompiledChip

    # The scheduler is a new process, which finds the plugin only through its entry point. Without the
    # plugin SGLang would load the checkpoint and serve it from the host CPU.
    if all(plugin is not register_plugin for plugin, _ in load_plugins_by_group(GENERAL_PLUGINS_GROUP).values()):
        raise RuntimeError("SGLang does not find the opentsp plugin: install the opentsp-tspc package in this "
                           "environment and allow it in SGLANG_PLUGINS")

    chip = CompiledChip(bundle, model_dir)
    rows = chip._rows
    try:
        context = usable_context(chip.info)
    finally:
        program = chip.info.grid_c[0]
        chip.close()
    if context < program:
        logger.warning("SGLang serves a context of %d tokens instead of the %d of the program, which needs %d more slots",
                       context, program, program - context)

    keys = (
        "OPENTSP_SGLANG_BUNDLE",
        "OPENTSP_SGLANG_MODEL",
        "OPENTSP_ENGINE_LABEL",
        "OPENTSP_OBSERVATION_LOG",
        "OPENTSP_SGLANG_STRICT_GUARD",
        "OPENTSP_STRICT_STEP_GUARD",
        "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN",
    )
    saved = {k: os.environ.get(k) for k in keys}
    os.environ["OPENTSP_SGLANG_BUNDLE"] = str(Path(bundle).resolve())
    os.environ["OPENTSP_SGLANG_MODEL"] = str(Path(model_dir).resolve())
    os.environ["OPENTSP_ENGINE_LABEL"] = "sglang"
    os.environ["SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN"] = "1"
    if observation_log is not None:
        os.environ["OPENTSP_OBSERVATION_LOG"] = str(Path(observation_log).resolve())
    if strict_host_guard:
        os.environ["OPENTSP_SGLANG_STRICT_GUARD"] = "1"
        os.environ["OPENTSP_STRICT_STEP_GUARD"] = "1"

    register_plugin()
    kwargs = {
        "model_path": str(model_dir),
        "device": "cpu",
        "dtype": "float32",
        "page_size": 16,
        "disable_overlap_schedule": True,
        "disable_cuda_graph": True,
        "chunked_prefill_size": 16,
        "max_running_requests": rows,
        "max_prefill_tokens": max(16, rows),
        "context_length": context,
        "mamba_track_interval": 16,
        "skip_server_warmup": True,
    }
    kwargs.update(engine_overrides)
    engine = SglEngine(**kwargs)
    try:
        yield engine
    finally:
        try:
            engine.shutdown()
        finally:
            for k, val in saved.items():
                if val is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = val


def _subproc_guard_breach_probe(ledger_path_str: str, queue):
    """Spawned subprocess breach probe verifying HOST_MODEL_ARITHMETIC traps in worker processes."""
    try:
        os.environ["OPENTSP_OBSERVATION_LOG"] = ledger_path_str
        os.environ["OPENTSP_HOST_GUARD"] = "1"
        os.environ["OPENTSP_DISALLOW_HELPERS"] = "1"
        root = str(Path(__file__).resolve().parent.parent)
        if root not in sys.path:
            sys.path.insert(0, root)
        from opentsp_adapters.observer import (
            HostDeviceLedger,
            HostExecutionGuard,
            HostPolicyViolation,
            ModelValueTaint,
        )

        ledger = HostDeviceLedger.from_env()
        arr = ModelValueTaint.taint_array(np.ones((2, 2), np.float32), source="sglang_worker", ledger=ledger)
        try:
            with HostExecutionGuard.from_env(ledger=ledger):
                _ = arr @ np.ones((2, 2), np.float32)
            queue.put({"code": None})
        except HostPolicyViolation as exc:
            queue.put({"code": exc.code})
    except BaseException as exc:
        queue.put({"error": f"{type(exc).__name__}: {exc}"})
