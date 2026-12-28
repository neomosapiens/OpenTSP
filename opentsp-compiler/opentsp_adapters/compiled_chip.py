"""Admitted compiler bundles behind the OpenTSP SDK's existing serving Chip API.

vLLM request bookkeeping remains in the SDK worker/model runner. Compiled
greedy results bypass the host sampler; full logits retain SDK sampling. The
adapter accepts one synchronous token lane with KV and sequence-resident state.
"""
from contextlib import contextmanager
import hashlib
from pathlib import Path
from threading import Lock
import os

import numpy as np

from tspc import handoff, step_args
from tspc.executor import StepBatch
from tspc.faults import AdmissionError, DeviceFault
from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster, _address_contract
from opentsp_adapters._serving_models import open_model
from tspc.model_binding import execution_identity, validate_binding


@contextmanager
def _null_ctx():
    yield


def _page_chain_digest(parent_digest: bytes, page_index: int, page_tokens: tuple[int, ...]) -> bytes:
    """Compact SHA-256 identity binding a physical page to its full causal prefix history."""
    h = hashlib.sha256()
    h.update(len(parent_digest).to_bytes(4, 'little'))
    h.update(parent_digest)
    h.update(int(page_index).to_bytes(8, 'little', signed=False))
    h.update(len(page_tokens).to_bytes(4, 'little'))
    for tok in page_tokens:
        h.update(int(tok).to_bytes(8, 'little', signed=True))
    return h.digest()


def _full_chain_digest(prefix: tuple[int, ...]) -> bytes:
    parent = b''
    for idx, start in enumerate(range(0, len(prefix), 16)):
        parent = _page_chain_digest(parent, idx, prefix[start : start + 16])
    return parent


class CompiledChip:
    def __init__(self, bundle, model_dir, *, ots_asm=None, device_driver=None, observer=None):
        from opentsp_vllm.contracts import ChipInfo
        if 'kv_dtype' not in ChipInfo.__dataclass_fields__:
            raise AdmissionError('compiled serving requires the SDK kv_dtype extension shipped in tspc/docs/opentsp-vllm-kv-dtype.patch')
        path=Path(bundle)
        self._bundle=DeploymentManifest.read(path/'deployment.json' if path.is_dir() else path)
        data=self._bundle.data
        self._model=open_model(model_dir)
        self._spec=self._model.spec
        spec=self._spec
        model=self._model
        validate_binding(self._bundle.root,data,spec)
        if (data.get('execution_kind','decoder') != 'decoder' or data['dp_replicas'] != 1 or data['rows'] < 1 or
                data['input_mode'] not in model.input_modes or data['output_mode'] not in ('full_logits','greedy_id') or
                data['weight_dtype'] not in model.weight_dtypes or data['layers'] != spec.layers or data['vocab_size'] != spec.vocab or data['page_size'] != 16):
            raise AdmissionError('compiled serving requires matching model/precision/input semantics, positive row capacity and 16-token pages')
        if data['output_mode']=='greedy_id' and ('output_mode' not in ChipInfo.__dataclass_fields__):
            raise AdmissionError('device greedy serving requires the SDK compiled-output extension')
        if getattr(model,'kv_layer_ids',None) is not None and 'kv_layer_ids' not in ChipInfo.__dataclass_fields__:
            raise AdmissionError('hybrid serving requires the SDK explicit-KV-layer extension')
        graph=self._bundle.topology()
        self._admission=admit_cluster(self._bundle,range(graph['chips']),graph)
        writable_end=data['slots']-1
        dp_sizes=set()
        for stage in data['stages']:
            template=self._admission.templates[stage['tmpl_key']]
            for tensor in template.manifest['state_layout']['tensors']:
                kind,_=handoff.tensor_addressing(data,stage,tensor)
                if kind not in ('token','sequence'):
                    raise AdmissionError('compiled serving requires token or sequence state addressing')
                if kind=='sequence' and data['state_slots'] < 1:
                    raise AdmissionError('compiled hybrid serving requires an active sequence-state slot')
                t_dp, t_ranks = set(), set()
                for placement in tensor.get('placements', ()):
                    d = int(placement.get('dp_size', 1))
                    r = int(placement.get('dp_rank', 0))
                    if d < 1 or not (0 <= r < d):
                        raise AdmissionError('compiled serving has invalid DP placement metadata')
                    t_dp.add(d)
                    if d > 1:
                        t_ranks.add(r)
                if len(t_dp) > 1:
                    raise AdmissionError('compiled serving requires uniform dp_size per state tensor')
                if t_dp:
                    d = next(iter(t_dp))
                    if d > 1 and t_ranks != set(range(d)):
                        raise AdmissionError('compiled serving requires contiguous DP rank coverage')
                    dp_sizes.add(d)
            descriptors=step_args.arg_listing(template.l1_text)
            _,padding=_address_contract(template,descriptors,data['state_slots'],data['rows'])
            writable_end=min(writable_end,padding.get('slots',writable_end))
        non_unit_dp = dp_sizes - {1}
        if len(non_unit_dp) > 1:
            raise AdmissionError('compiled serving requires uniform DP degree across stages')
        dp_size = next(iter(non_unit_dp)) if non_unit_dp else 1
        if dp_size > 1 and data['rows'] % dp_size != 0:
            raise AdmissionError('compiled serving requires rows divisible by mesh DP degree')
        blocks=writable_end//16
        context=min(int(data.get('capacity',{}).get('context',data['slots'])),(blocks-1)*16,model.max_positions)
        if data.get('window',0):context=min(context,int(data['window'])*16)
        if blocks < 2 or context < 1:raise AdmissionError('compiled serving needs a null block, a user block and a separate sink page')
        extra={}
        if 'output_mode' in ChipInfo.__dataclass_fields__:extra['output_mode']=data['output_mode']
        if 'kv_layer_ids' in ChipInfo.__dataclass_fields__:extra['kv_layer_ids']=getattr(model,'kv_layer_ids',None)
        self._info=ChipInfo(model.layers,model.vocab,model.hidden,model.heads,blocks,(context,),
                           kv_heads=model.kv_heads,head_size=model.head_dim,kv_dtype='f16',**extra)
        self._assembler=ots_asm or os.environ.get('OTS_ASM')
        if not self._assembler:raise AdmissionError('compiled serving requires OTS_ASM')
        from opentsp_adapters.observer import HostDeviceLedger
        self._ledger = observer if observer is not None else HostDeviceLedger.from_env()
        self._engine_name = os.environ.get('OPENTSP_ENGINE_LABEL', 'vllm')
        self._source_digest = execution_identity(data)
        self._expected_chips = int(graph['chips'])
        self._rows = int(data['rows'])
        self._dp_size = dp_size
        self._rows_per_dp = self._rows // dp_size
        self._budget = self._rows  # tokens of one engine step; make_chip takes the engine's, run in steps of rows
        self._state_slots = int(data.get('state_slots', 0))
        self._driver=device_driver
        self._cluster=self._replica=self._embed=None
        self._failure=None
        self._closed=False
        self._active=None
        self._next_position=0
        self._generation = 0
        self._prefix = ()
        # Physical page -> (logical page, committed rows) in the current context.
        self._pages = {}
        self._page_prefixes = {}
        self._page_dp = {}
        self._page_chain = {}
        self._page_gen = {}
        self._page_gen_seq = 0
        self._req_state = {}
        self._req_dp = {}
        self._dp_seq = 0
        self._slot_owner = {}
        self._slot_seq = 0
        self._state_snapshots = {}
        self._lock=Lock()

    @property
    def info(self):return self._info

    @property
    def failure(self):return self._failure

    def _check(self):
        from opentsp_vllm.contracts import TspChipError
        if self._closed or self._failure or self._replica is None:
            raise TspChipError('compiled chip is closed, failed or not loaded')

    def load_model(self, source):
        with self._lock:
            if self._closed or self._failure or self._cluster is not None:
                raise RuntimeError('compiled chip must be newly constructed before loading a model')
            if not self._model.matches(source):
                raise AdmissionError('checkpoint configuration differs from the compiled serving model')
            resident,embed=self._model.residents(source,self._bundle.data)
            driver = self._driver
            if driver is None and self._ledger is not None:
                from opentsp_adapters.observer import ObservedDriverFactory
                driver = ObservedDriverFactory(
                    self._ledger,
                    profile=self._bundle.data['profile'],
                    source_digest=self._source_digest,
                )
            try:
                cluster=BundleLoader(str(self._assembler)).load(self._admission,resident,device_driver=driver)
            except Exception as error:
                self._failure=str(error)
                raise
            self._cluster,self._replica,self._embed=cluster,cluster.replicas[0],embed

    def warm_up(self):
        with self._lock:self._check()  # ordinary loading already calibrates the program

    def _allocate_state_slot(self, req_id, active_reqs):
        """Give a request its own sequence-state slot, which stays its own until the request is released.

        The engine may keep more requests alive than there are slots, and need not name all of them in a
        step. When no slot is free, the least recently used idle request gives up its slot; its state is
        kept and `_restore_state_slot` puts it back when that request runs again.
        """
        if not self._state_slots:
            return 0
        self._slot_seq += 1
        for slot, (owner, _) in self._slot_owner.items():
            if owner == req_id:
                self._slot_owner[slot] = (req_id, self._slot_seq)
                return slot
        slot = next((slot for slot in range(self._state_slots) if slot not in self._slot_owner), None)
        if slot is None:
            idle = [(seq, slot) for slot, (owner, seq) in self._slot_owner.items() if owner not in active_reqs]
            if not idle:
                raise AdmissionError('no free sequence state slot available for concurrent requests')
            _, slot = min(idle)
            state = self._req_state.get(self._slot_owner[slot][0])
            if state is not None:
                state['saved_state'] = self._read_slot(slot, 'evict_request_state_slot')
        self._slot_owner[slot] = (req_id, self._slot_seq)
        return slot

    def _read_slot(self, slot, reason):
        from opentsp_adapters.observer import HostExecutionGuard
        with HostExecutionGuard.allow_host_read(reason):
            return self._replica.read_state_slot(slot)

    def _restore_state_slot(self, req, slot):
        """Make `slot` hold the state after the first `num_computed` tokens of `req`."""
        from opentsp_adapters.observer import HostExecutionGuard
        state = self._req_state.get(req.req_id)
        if req.num_computed == 0:
            value = {key: np.zeros_like(old) for key, old in self._read_slot(slot, 'reset_request_state_slot').items()}
        elif state is not None and state['next_position'] == req.num_computed:
            value = state.pop('saved_state', None)
        else:
            value = self._state_snapshots[tuple(req.token_ids[:req.num_computed])]
        if value is not None:
            with HostExecutionGuard.allow_host_read('restore_request_state_slot'):
                self._replica.write_state_slot(slot, value)

    def release_requests(self, req_ids):
        """Forget finished or aborted requests, so that their sequence-state slots can be reused."""
        with self._lock:
            for req_id in req_ids:
                self._req_state.pop(req_id, None)
                if hasattr(self, '_req_dp'):
                    self._req_dp.pop(req_id, None)
                for slot in [slot for slot, (owner, _) in self._slot_owner.items() if owner == req_id]:
                    del self._slot_owner[slot]

    def _assign_dp_ranks(self, req_list):
        """Return a deterministic, side-effect-free DP-rank assignment for every request in `req_list`.

        Existing owners keep their rank; new requests hitting cached prefix pages inherit that prefix's
        rank; brand-new requests balance across least-loaded ranks so independent requests run concurrently.
        """
        from opentsp_vllm.contracts import StepPlanError
        dp_size = getattr(self, '_dp_size', 1)
        if dp_size <= 1:
            return {req.req_id: 0 for req in req_list}
        assigned = {}
        load = [0] * dp_size
        for rank in self._req_dp.values():
            load[rank] += 1
        new_reqs = []
        for req in req_list:
            pos = req.num_computed
            prefix_blocks = req.block_ids[: (pos + 15) // 16] if pos > 0 else ()
            prefix_ranks = {self._page_dp[b] for b in prefix_blocks if b in self._page_dp}
            if len(prefix_ranks) > 1:
                raise StepPlanError('continuation prefix pages span multiple DP ranks')
            existing = self._req_dp.get(req.req_id)
            if existing is not None:
                if prefix_ranks and existing not in prefix_ranks:
                    raise StepPlanError('continuation prefix pages belong to another DP rank')
                assigned[req.req_id] = existing
            elif prefix_ranks:
                rank = next(iter(prefix_ranks))
                assigned[req.req_id] = rank
                load[rank] += 1
            else:
                new_reqs.append(req)
        start = self._dp_seq % dp_size
        for req in new_reqs:
            rank = min(range(dp_size), key=lambda d: (load[d], (d - start) % dp_size))
            assigned[req.req_id] = rank
            load[rank] += 1
        return assigned

    def _drop_unreachable_snapshots(self):
        """A prefix hit needs the prefix's last page, so a snapshot is useless once that page is gone."""
        if self._state_snapshots:
            page_chain = getattr(self, '_page_chain', None)
            if page_chain is not None:
                live = {(page, self._page_prefixes.get(block), page_chain.get(block))
                        for block, (page, count) in self._pages.items() if count == 16}
                for prefix in [prefix for prefix in self._state_snapshots
                               if (len(prefix) // 16 - 1, prefix[-16:], _full_chain_digest(prefix)) not in live]:
                    del self._state_snapshots[prefix]
            else:
                live = {(page, self._page_prefixes.get(block)) for block, (page, count) in self._pages.items() if count == 16}
                for prefix in [prefix for prefix in self._state_snapshots
                               if (len(prefix) // 16 - 1, prefix[-16:]) not in live]:
                    del self._state_snapshots[prefix]

    def _plan(self, requests):
        from opentsp_vllm.contracts import PlanRequest,Lane,StepPlan,StepPlanError
        def require(condition,message):
            if not condition:raise StepPlanError(message)
        if self._rows == 1:
            require(isinstance(requests,(tuple,list)) and len(requests)==1,'compiled serving schedules exactly one token request')
            request=requests[0]
            require(isinstance(request,PlanRequest),'compiled serving requires an SDK PlanRequest')
            require(isinstance(request.req_id,str) and bool(request.req_id),'invalid request ID')
            require(type(request.num_scheduled) is int and request.num_scheduled==1,'compiled serving schedules one token per call')
            position=request.num_computed
            require(type(position) is int and 0 <= position < self.info.grid_c[0],'compiled context limit exceeded')
            try:tokens,blocks=tuple(request.token_ids),tuple(request.block_ids)
            except TypeError as error:raise StepPlanError('token IDs and block IDs must be sequences') from error
            require(position < len(tokens) <= self.info.grid_c[0] and
                    all(type(token) is int and 0 <= token < self.info.vocab for token in tokens),'invalid known tokens')
            needed=position//16+1
            require(len(blocks)>=needed and all(type(block) is int and 0 < block < self.info.num_blocks for block in blocks) and
                    len(set(blocks))==len(blocks),'invalid physical block table, null block or sink page')
            require(position==0 or (request.req_id==self._active and position==self._next_position),
                    'a different or replayed context must restart at token zero')
            if position:
                require(tokens[:position] == self._prefix, 'continuation changed the consumed prefix')
                page_chain = getattr(self, '_page_chain', None)
                parent = b''
                for index in range((position+15)//16):
                    committed = min(16, position-index*16)
                    blk = blocks[index]
                    seg = tokens[index*16 : index*16 + committed]
                    require(self._pages.get(blk) == (index, committed),
                            'continuation requires a live page or an explicit page copy')
                    if page_chain is not None:
                        expected_chain = _page_chain_digest(parent, index, seg)
                        require(page_chain.get(blk) == expected_chain,
                                'continuation requires live matching causal prefix chain')
                        parent = expected_chain
            logits=position==len(tokens)-1
            lane=Lane(request.req_id,tokens[position],position,blocks[:needed],logits)
            plan=StepPlan((1,1,self.info.grid_c[0]),(lane,),1,int(logits),(request.req_id,) if logits else ())
            plan._owner=self
            plan._generation=self._generation
            plan._source=PlanRequest(request.req_id,tokens,blocks,position,1)
            return plan

        require(isinstance(requests,(tuple,list)) and 1 <= len(requests) <= self._rows,
                f'compiled serving schedules 1..{self._rows} requests')
        require(not self._state_slots or len(requests) <= self._state_slots,
                f'compiled serving holds sequence state for {self._state_slots} requests at once')
        lanes, logit_req_ids, sources = [], [], []
        seen_ids = set()
        step_reads, step_writes = set(), set()
        total_scheduled = 0
        dp_size = getattr(self, '_dp_size', 1)
        page_chain = getattr(self, '_page_chain', None)
        page_gen = getattr(self, '_page_gen', None)
        live_owner_blocks = None
        for request in requests:
            require(isinstance(request,PlanRequest),'compiled serving requires an SDK PlanRequest')
            require(isinstance(request.req_id,str) and bool(request.req_id) and request.req_id not in seen_ids,
                    'invalid or duplicate request ID')
            seen_ids.add(request.req_id)
            require(type(request.num_scheduled) is int and request.num_scheduled >= 1,'invalid num_scheduled')
            position = request.num_computed
            total_scheduled += request.num_scheduled
            require(total_scheduled <= self._budget, f'scheduled tokens exceed the token budget {self._budget}')
            require(type(position) is int and 0 <= position and position + request.num_scheduled <= self.info.grid_c[0],
                    'compiled context limit exceeded')
            try:tokens,blocks=tuple(request.token_ids),tuple(request.block_ids)
            except TypeError as error:raise StepPlanError('token IDs and block IDs must be sequences') from error
            require(position + request.num_scheduled <= len(tokens) <= self.info.grid_c[0] and
                    all(type(token) is int and 0 <= token < self.info.vocab for token in tokens),'invalid known tokens')
            last_pos = position + request.num_scheduled - 1
            needed = last_pos // 16 + 1
            require(len(blocks)>=needed and all(type(block) is int and 0 < block < self.info.num_blocks for block in blocks) and
                    len(set(blocks))==len(blocks),'invalid physical block table, null block or sink page')
            state = self._req_state.get(request.req_id)
            if position > 0:
                if state is not None and position == state['next_position']:
                    require(tokens[:position] == state['prefix'], 'continuation changed the consumed prefix')
                else:
                    # Prefix-cache reuse or fork from committed block boundaries.
                    if self._state_slots > 0:
                        require(tokens[:position] in self._state_snapshots,
                                'hybrid prefix hit requires a saved sequence-state boundary snapshot')
                expected_gens = state.get('block_gens') if (state is not None and position == state['next_position']) else None
                prev_blocks = state.get('blocks', ()) if (state is not None and position == state['next_position']) else ()
                parent = b''
                for index in range((position + 15) // 16):
                    committed = min(16, position - index * 16)
                    blk = blocks[index]
                    seg = tokens[index * 16 : index * 16 + committed]
                    require(self._pages.get(blk) == (index, committed) and
                            self._page_prefixes.get(blk) == seg,
                            'continuation requires live matching prefix pages')
                    if expected_gens is not None and page_gen is not None and index < len(prev_blocks) and blk == prev_blocks[index]:
                        require(page_gen.get(blk) == expected_gens[index],
                                'continuation requires live matching causal prefix generation')
                    if page_chain is not None:
                        expected_chain = _page_chain_digest(parent, index, seg)
                        require(page_chain.get(blk) == expected_chain,
                                'continuation requires live matching causal prefix chain')
                        parent = expected_chain
            ro_end = position // 16
            req_reads = set(blocks[:ro_end])
            req_writes = set(blocks[ro_end:needed])
            require(not (req_writes & step_writes), 'concurrent requests share a writable page')
            require(not (req_writes & step_reads), 'writable page overlaps another request prefix page')
            require(not (req_reads & step_writes), 'prefix page overlaps another request writable page')
            if req_writes:
                if live_owner_blocks is None:
                    live_owner_blocks = {}
                    for owner, owner_state in self._req_state.items():
                        if self._holds(owner_state):
                            for b in owner_state['blocks']:
                                live_owner_blocks.setdefault(b, set()).add(owner)
                for b in req_writes:
                    holders = live_owner_blocks.get(b)
                    if holders:
                        others = sorted(h for h in holders if h != request.req_id)
                        if others:
                            raise StepPlanError(f'writable page {b} is held by live request {others[0]!r}')
            step_reads.update(req_reads)
            step_writes.update(req_writes)
            sources.append(PlanRequest(request.req_id, tokens, blocks, position, request.num_scheduled))
            for offset in range(request.num_scheduled):
                cur_pos = position + offset
                row_needed = cur_pos // 16 + 1
                needs_logits = (cur_pos == len(tokens) - 1)
                lanes.append(Lane(request.req_id, tokens[cur_pos], cur_pos, blocks[:row_needed], needs_logits))
                if needs_logits:
                    logit_req_ids.append(request.req_id)
        if dp_size > 1:
            assigned_dp = self._assign_dp_ranks(sources)
            for src_req in sources:
                if src_req.num_computed > 0:
                    rank = assigned_dp[src_req.req_id]
                    for index in range((src_req.num_computed + 15) // 16):
                        require(self._page_dp.get(src_req.block_ids[index]) == rank,
                                'continuation prefix pages belong to another DP rank')
        plan = StepPlan((max(self._rows, len(lanes)), max(1, len(logit_req_ids)), self.info.grid_c[0]),
                        tuple(lanes), len(lanes), len(logit_req_ids), tuple(logit_req_ids))
        plan._owner = self
        plan._generation = self._generation
        plan._source = tuple(sources)
        return plan

    def plan_step(self, requests):
        with self._lock:
            self._check()
            return self._plan(requests)

    def _failed_io(self, error):
        self._failure=f'{type(error).__name__}: {error}'
        if self._replica is not None:self._replica.program.failed=True
        return error.after_side_effects(scope='replica') if isinstance(error,DeviceFault) else error

    def step(self, plan):
        from opentsp_vllm.contracts import ChipResult,StepPlanError
        from opentsp_adapters.observer import HostDeviceLedger, HostExecutionGuard
        guard_ctx = (
            HostExecutionGuard(
                ledger=self._ledger,
                strict_math=True,
                disallow_model_helpers=True,
                disallow_undeclared_reads=True,
            )
            if os.environ.get('OPENTSP_STRICT_STEP_GUARD') == '1'
            else _null_ctx()
        )
        with self._lock, guard_ctx:
            self._check()
            if getattr(plan,'_owner',None) is not self:raise StepPlanError('plan belongs to another compiled chip')
            if getattr(plan, '_generation', None) != self._generation:
                raise StepPlanError('compiled plan predates a state transition')
            src = plan._source
            req_list = [src] if self._rows == 1 else list(src)
            try:
                expected=self._plan(req_list)
                same=all(getattr(plan,name)==getattr(expected,name) for name in
                         ('bucket','lanes','n_real','n_logits','logit_req_ids','patches'))
            except (TypeError,ValueError,AttributeError) as error:
                raise StepPlanError(f'invalid compiled plan: {error}') from error
            if not same:raise StepPlanError('compiled plan metadata changed after planning')
            from opentsp_adapters.observer import _token_prefix_digest
            if self._rows == 1:
                lane=expected.lanes[0]
                inputs=self._model.inputs(lane.token,lane.position,self._embed,self._bundle.data)
                slot=lane.block_table[lane.position//16]*16+lane.position%16
                batch=StepBatch(inputs,np.array([slot],np.int32),np.array([lane.block_table],np.int32),
                    np.array([lane.position+1],np.int32),np.array([0,1],np.int32),np.array([0],np.int32),
                    np.array([0] if lane.logits else [],np.int32))
                self._replica.classify(batch)
                row_prev_d = _token_prefix_digest(expected._source.token_ids[:lane.position])
                row_cur_d = _token_prefix_digest(expected._source.token_ids[:lane.position + 1])
                trace_ctx = (
                    self._ledger.trace_step(
                        self._engine_name,
                        input_digest=HostDeviceLedger.digest_arrays(inputs),
                        batch_info={'rows': 1, 'req_id': lane.req_id, 'req_ids': [lane.req_id], 'position': lane.position},
                        source_digest=self._source_digest,
                        expected_chips=self._expected_chips,
                        row_req_ids=[lane.req_id],
                        row_prefix_digests=[row_prev_d],
                        row_chain_digests=[row_cur_d],
                        **self._token_trace([lane.token], [lane.position], [0] if lane.logits else []),
                    )
                    if self._ledger is not None
                    else _null_ctx()
                )
                try:
                    with trace_ctx as step_info:
                        if lane.position==0:self._replica.reset_state()
                        result=self._replica.step(batch)
                        if step_info is not None:
                            self._record_outputs(step_info, result.outputs)
                except Exception as error:
                    raise self._failed_io(error) from error
                if lane.position == 0:
                    self._pages.clear()
                    self._page_prefixes.clear()
                    if hasattr(self, '_page_chain'):
                        self._page_chain.clear()
                    if hasattr(self, '_page_gen'):
                        self._page_gen.clear()
                    self._req_state.clear()
                page, offset = divmod(lane.position, 16)
                blk = lane.block_table[page]
                seg = expected._source.token_ids[page*16 : lane.position+1]
                self._pages[blk] = (page, offset+1)
                self._page_prefixes[blk] = seg
                if hasattr(self, '_page_chain') and hasattr(self, '_page_gen'):
                    parent_digest = b'' if page == 0 else self._page_chain[lane.block_table[page - 1]]
                    self._page_chain[blk] = _page_chain_digest(parent_digest, page, seg)
                    self._page_gen_seq += 1
                    self._page_gen[blk] = self._page_gen_seq
                self._prefix = expected._source.token_ids[:lane.position+1]
                self._req_state[lane.req_id] = {
                    'prefix': self._prefix,
                    'next_position': lane.position + 1,
                    'blocks': lane.block_table,
                    **({'block_gens': tuple(self._page_gen[b] for b in lane.block_table)}
                       if hasattr(self, '_page_gen') else {}),
                }
                self._generation += 1
                self._active,self._next_position=lane.req_id,lane.position+1
                if self._bundle.data['output_mode']=='greedy_id':
                    return ChipResult(None,result.cycles,sampled_token_ids=result.outputs.copy())
                return ChipResult(result.outputs.copy(),result.cycles)

            # Multi-row causal batching execution (rows > 1).
            active_ids = {r.req_id for r in req_list}
            assigned_slots = {}
            try:
                for req in req_list:
                    slot = assigned_slots[req.req_id] = self._allocate_state_slot(req.req_id, active_ids)
                    if self._state_slots > 0:
                        self._restore_state_slot(req, slot)
            except Exception as error:
                raise self._failed_io(error) from error

            # A wave holds at most rows tokens; with sequence state it also ends at each page boundary.
            # With intra-replica DP (dp_size > 1), every request stays pinned to its owning DP rank's row slice.
            dp_size = getattr(self, '_dp_size', 1)
            assigned_dp = self._assign_dp_ranks(req_list) if dp_size > 1 else None
            new_dp_count = sum(1 for req in req_list if req.req_id not in self._req_dp) if dp_size > 1 else 0
            sub_waves = (
                self._partition_waves_dp(req_list, assigned_dp)
                if dp_size > 1
                else [(wave, None) for wave in self._partition_waves(req_list)]
            )
            total_cycles = 0
            logit_chunks, logit_owners = [], []
            for wave_reqs, wave_rows in sub_waves:
                wave_tokens, wave_positions, wave_slots, wave_tables = [], [], [], []
                wave_vis_lens, cu_q, wave_sslots, wave_logits = [], [0], [], []
                wave_req_ids, wave_dp_ranks, wave_prefix_digests, wave_chain_digests = [], [], [], []
                row_cursor = 0
                for wr in wave_reqs:
                    wave_sslots.append(assigned_slots[wr.req_id])
                    wave_vis_lens.append(wr.num_computed + wr.num_scheduled)
                    wave_tables.append(list(wr.block_ids[: (wr.num_computed + wr.num_scheduled - 1) // 16 + 1]))
                    wr_dp = assigned_dp[wr.req_id] if dp_size > 1 else 0
                    for off in range(wr.num_scheduled):
                        p = wr.num_computed + off
                        wave_tokens.append(wr.token_ids[p])
                        wave_positions.append(p)
                        wave_req_ids.append(wr.req_id)
                        wave_dp_ranks.append(wr_dp)
                        wave_prefix_digests.append(_token_prefix_digest(wr.token_ids[:p]))
                        wave_chain_digests.append(_token_prefix_digest(wr.token_ids[:p + 1]))
                        wave_slots.append(wr.block_ids[p // 16] * 16 + p % 16)
                        if off == wr.num_scheduled - 1 and p == len(wr.token_ids) - 1:
                            wave_logits.append(row_cursor)
                            logit_owners.append(wr.req_id)
                        row_cursor += 1
                    cu_q.append(row_cursor)
                width = max(len(t) for t in wave_tables)
                padded_table = np.zeros((len(wave_tables), width), np.int32)
                for idx, tbl in enumerate(wave_tables):
                    padded_table[idx, :len(tbl)] = tbl
                inputs = self._model.batch_inputs(wave_tokens, wave_positions, self._embed, self._bundle.data)
                extra_batch = ({'row_placement': np.asarray(wave_rows, np.int32)} if wave_rows is not None else {})
                batch = StepBatch(
                    inputs,
                    np.asarray(wave_slots, np.int32),
                    padded_table,
                    np.asarray(wave_vis_lens, np.int32),
                    np.asarray(cu_q, np.int32),
                    np.asarray(wave_sslots, np.int32),
                    np.asarray(wave_logits, np.int32),
                    **extra_batch,
                )
                self._replica.classify(batch)
                batch_info = {'rows': len(wave_tokens), 'req_ids': wave_req_ids, 'wave_req_ids': [wr.req_id for wr in wave_reqs]}
                if dp_size > 1:
                    batch_info['row_dp_ranks'] = wave_dp_ranks
                if wave_rows is not None:
                    batch_info['row_placement'] = list(wave_rows)
                trace_ctx = (
                    self._ledger.trace_step(
                        self._engine_name,
                        input_digest=HostDeviceLedger.digest_arrays(inputs),
                        batch_info=batch_info,
                        source_digest=self._source_digest,
                        expected_chips=self._expected_chips,
                        row_req_ids=wave_req_ids,
                        row_dp_ranks=wave_dp_ranks if dp_size > 1 else None,
                        row_placement=wave_rows,
                        row_prefix_digests=wave_prefix_digests,
                        row_chain_digests=wave_chain_digests,
                        **self._token_trace(wave_tokens, wave_positions, wave_logits),
                    )
                    if self._ledger is not None
                    else _null_ctx()
                )
                try:
                    with trace_ctx as step_info:
                        result = self._replica.step(batch)
                        if step_info is not None:
                            self._record_outputs(step_info, result.outputs)
                except Exception as error:
                    raise self._failed_io(error) from error
                total_cycles += int(result.cycles)
                if len(wave_logits):
                    logit_chunks.append(result.outputs.copy())
                page_chain = getattr(self, '_page_chain', None)
                page_gen = getattr(self, '_page_gen', None)
                for wr in wave_reqs:
                    end_pos = wr.num_computed + wr.num_scheduled
                    parent_cache = {}
                    for p in range(wr.num_computed, end_pos):
                        page, off = divmod(p, 16)
                        blk = wr.block_ids[page]
                        seg = tuple(wr.token_ids[page * 16 : p + 1])
                        self._pages[blk] = (page, off + 1)
                        self._page_prefixes[blk] = seg
                        if p == end_pos - 1 or off == 15:
                            if page_chain is not None:
                                if page == 0:
                                    parent_digest = b''
                                elif page - 1 in parent_cache:
                                    parent_digest = parent_cache[page - 1]
                                else:
                                    parent_digest = page_chain[wr.block_ids[page - 1]]
                                digest = _page_chain_digest(parent_digest, page, seg)
                                parent_cache[page] = digest
                                page_chain[blk] = digest
                            if page_gen is not None:
                                self._page_gen_seq += 1
                                page_gen[blk] = self._page_gen_seq
                        if dp_size > 1:
                            self._page_dp[blk] = assigned_dp[wr.req_id]
                    if dp_size > 1:
                        self._req_dp[wr.req_id] = assigned_dp[wr.req_id]
                    req_blocks = tuple(wr.block_ids[: (end_pos - 1) // 16 + 1])
                    self._req_state[wr.req_id] = {
                        'prefix': tuple(wr.token_ids[:end_pos]),
                        'next_position': end_pos,
                        'blocks': req_blocks,
                        **({'block_gens': tuple(page_gen[b] for b in req_blocks)} if page_gen is not None else {}),
                        **({'dp_rank': assigned_dp[wr.req_id]} if dp_size > 1 else {}),
                    }
                    if self._state_slots > 0 and end_pos % 16 == 0:
                        with HostExecutionGuard.allow_host_read('boundary_state_snapshot'):
                            self._state_snapshots[tuple(wr.token_ids[:end_pos])] = self._replica.read_state_slot(assigned_slots[wr.req_id])

            if dp_size > 1 and new_dp_count:
                self._dp_seq = (self._dp_seq + new_dp_count) % dp_size
            self._generation += 1
            # The caller reads the rows in the order of the plan, also where a request ended in an earlier wave.
            order = [logit_owners.index(req_id) for req_id in expected.logit_req_ids]
            logit_chunks = [np.concatenate(logit_chunks, axis=0)[order]] if logit_chunks else []
            if self._bundle.data['output_mode'] == 'greedy_id':
                merged = np.concatenate(logit_chunks, axis=0) if logit_chunks else np.empty((0,), np.int32)
                return ChipResult(None, total_cycles, sampled_token_ids=merged)
            merged = np.concatenate(logit_chunks, axis=0) if logit_chunks else np.empty((0, self.info.vocab), np.float32)
            return ChipResult(merged, total_cycles)

    def _token_trace(self, tokens, positions, logit_rows):
        """Name every row of a device-greedy step, so that a reader can join it to the served requests."""
        if self._bundle.data['output_mode'] != 'greedy_id' or self._bundle.data['input_mode'] != 'token_ids':
            return {}
        return {'tokens': [[0, p, t] for t, p in zip(tokens, positions, strict=True)], 'logit_rows': logit_rows}

    def _record_outputs(self, step_info, outputs):
        from opentsp_adapters.observer import HostDeviceLedger
        if self._bundle.data['output_mode'] == 'greedy_id':
            step_info['output_ids'] = np.asarray(outputs).ravel().tolist()
        else:
            step_info['output_digest'] = HostDeviceLedger.digest_arrays(
                outputs if isinstance(outputs, tuple) else (outputs,))

    def _partition_waves(self, req_list):
        """Device steps of one engine step, in order: each holds at most rows tokens and every request's tokens in order.

        The state is saved after a wave, so with sequence state a wave takes every request at most to its next page
        boundary."""
        from opentsp_vllm.contracts import PlanRequest
        waves, rest = [], list(req_list)
        while rest:
            wave, later, free = [], [], self._rows
            for r in rest:
                take = min(r.num_scheduled, free)
                if self._state_slots > 0:
                    take = min(take, 16 - r.num_computed % 16)
                if take:
                    wave.append(PlanRequest(r.req_id, r.token_ids, r.block_ids, r.num_computed, take))
                    free -= take
                if r.num_scheduled > take:
                    later.append(PlanRequest(r.req_id, r.token_ids, r.block_ids, r.num_computed + take,
                                             r.num_scheduled - take))
            waves.append(wave)
            rest = later
        return waves

    def _partition_waves_dp(self, req_list, assigned_dp):
        """Device steps honoring persistent per-request DP rank ownership and page boundaries."""
        from opentsp_vllm.contracts import PlanRequest
        dp_size = self._dp_size
        rows_per_dp = self._rows_per_dp
        waves, rest = [], list(req_list)
        while rest:
            wave, later, wave_rows = [], [], []
            free = [rows_per_dp] * dp_size
            cursor = [d * rows_per_dp for d in range(dp_size)]
            for r in rest:
                rank = assigned_dp[r.req_id]
                take = min(r.num_scheduled, free[rank])
                if self._state_slots > 0:
                    take = min(take, 16 - r.num_computed % 16)
                if take:
                    wave.append(PlanRequest(r.req_id, r.token_ids, r.block_ids, r.num_computed, take))
                    wave_rows.extend(range(cursor[rank], cursor[rank] + take))
                    cursor[rank] += take
                    free[rank] -= take
                if r.num_scheduled > take:
                    later.append(PlanRequest(r.req_id, r.token_ids, r.block_ids, r.num_computed + take,
                                             r.num_scheduled - take))
            waves.append((wave, wave_rows))
            rest = later
        return waves

    def _blocks(self, values, *, destination=False):
        from opentsp_vllm.contracts import StepPlanError
        try:values=tuple(values)
        except TypeError as error:raise StepPlanError('block IDs must be a sequence') from error
        if any(type(block) is not int or not int(destination) <= block < self.info.num_blocks for block in values):
            raise StepPlanError('block ID is outside the compiled pool or targets the null block')
        return values

    def zero_pool(self):
        with self._lock:
            self._check()
            try:self._replica.reset_state()
            except Exception as error:raise self._failed_io(error) from error
            self._active,self._next_position=None,0
            self._generation += 1
            self._prefix = ()
            self._pages.clear()
            self._page_prefixes.clear()
            if hasattr(self, '_page_dp'):
                self._page_dp.clear()
            if hasattr(self, '_page_chain'):
                self._page_chain.clear()
            if hasattr(self, '_page_gen'):
                self._page_gen.clear()
            self._req_state.clear()
            if hasattr(self, '_req_dp'):
                self._req_dp.clear()
                self._dp_seq = 0
            self._slot_owner.clear()
            self._state_snapshots.clear()

    def zero_blocks(self, block_ids):
        with self._lock:
            self._check();blocks=self._blocks(block_ids)
            if not blocks:return
            try:
                self._replica.zero_pages(blocks)
                for block in blocks:
                    self._pages.pop(block, None)
                    self._page_prefixes.pop(block, None)
                    if hasattr(self, '_page_dp'):
                        self._page_dp.pop(block, None)
                    if hasattr(self, '_page_chain'):
                        self._page_chain.pop(block, None)
                    if hasattr(self, '_page_gen'):
                        self._page_gen.pop(block, None)
                self._drop_unreachable_snapshots()
                self._generation += 1
            except Exception as error:raise self._failed_io(error) from error

    def copy_blocks(self, copies):
        from opentsp_adapters.observer import HostExecutionGuard
        from opentsp_vllm.contracts import StepPlanError
        with self._lock:
            self._check()
            try:pairs=tuple(tuple(pair) for pair in copies)
            except TypeError as error:raise StepPlanError('block copies require pairs') from error
            if any(len(pair)!=2 for pair in pairs):raise StepPlanError('block copies require pairs')
            self._blocks([src for src,_ in pairs]);self._blocks([dst for _,dst in pairs],destination=True)
            try:
                # SDK pairs apply in order; multi-page copying snapshots all
                # sources at once, so issue one copy per ordered pair.
                with HostExecutionGuard.allow_host_read('kv_copy_pages'):
                    for src, dst in pairs:
                        self._replica.copy_pages([src], [dst])
                        if src in self._pages:
                            self._pages[dst] = self._pages[src]
                        else:
                            self._pages.pop(dst, None)
                        if src in self._page_prefixes:
                            self._page_prefixes[dst] = self._page_prefixes[src]
                        else:
                            self._page_prefixes.pop(dst, None)
                        if hasattr(self, '_page_dp'):
                            if src in self._page_dp:
                                self._page_dp[dst] = self._page_dp[src]
                            else:
                                self._page_dp.pop(dst, None)
                        if hasattr(self, '_page_chain'):
                            if src in self._page_chain:
                                self._page_chain[dst] = self._page_chain[src]
                            else:
                                self._page_chain.pop(dst, None)
                        if hasattr(self, '_page_gen'):
                            if src in self._page_gen:
                                if src != dst:
                                    self._page_gen_seq += 1
                                    self._page_gen[dst] = self._page_gen_seq
                            else:
                                self._page_gen.pop(dst, None)
                        self._generation += 1
                self._drop_unreachable_snapshots()
            except Exception as error:raise self._failed_io(error) from error

    def export_request_state(self, req_id: str) -> dict:
        """Export logical KV spans and hybrid sequence state for PD disaggregation."""
        from opentsp_adapters.observer import HostExecutionGuard, check_host_state_transfer
        check_host_state_transfer('request state export')
        with self._lock:
            self._check()
            st = self._req_state.get(req_id)
            if st is None:
                raise AdmissionError(f'unknown request state for export: {req_id!r}')
            blocks, pos, prefix = tuple(st['blocks']), int(st['next_position']), tuple(st['prefix'])
            if not self._holds(st):
                raise AdmissionError(f'the pages of request {req_id!r} have been reused')
            dp_size = getattr(self, '_dp_size', 1)
            dp_shard = None
            if dp_size > 1:
                dp_shard = self._req_dp.get(req_id)
                if type(dp_shard) is not int or not (0 <= dp_shard < dp_size):
                    raise AdmissionError(f'request {req_id!r} has no owning DP rank')
                if any(self._page_dp.get(b) != dp_shard for b in blocks):
                    raise AdmissionError(f'pages of request {req_id!r} do not match owning DP rank {dp_shard}')
            slot = self._request_slot(req_id)
            with HostExecutionGuard.allow_host_read('pd_request_export'):
                if dp_shard is None:
                    state = self._replica.export_request(blocks, pos, 0 if slot is None else slot)
                else:
                    state = self._replica.export_request(blocks, pos, 0 if slot is None else slot, dp_shard=dp_shard)
            return {
                'req_id': req_id,
                'prefix': prefix,
                'position': pos,
                'blocks': blocks,
                **({'dp_rank': dp_shard} if dp_shard is not None else {}),
                'kv_blocks': {key: [(index, len(value), value) for index, value in enumerate(values)]
                              for key, values in state['pages'].items()},
                'seq_state': {k: v.copy() for k, v in st.get('saved_state', state['sequence']).items()},
            }

    def _holds(self, state):
        """Whether the pages of a known request still hold its causal prefix chain and generation."""
        pos = state['next_position']
        if pos < 0 or len(state['prefix']) != pos:
            return False
        pages = [state['prefix'][start : start + 16] for start in range(0, pos, 16)]
        if len(state['blocks']) != len(pages):
            return False
        rank = state.get('dp_rank')
        expected_gens = state.get('block_gens')
        if expected_gens is not None and len(expected_gens) != len(pages):
            return False
        page_chain = getattr(self, '_page_chain', None)
        page_gen = getattr(self, '_page_gen', None)
        parent = b''
        for index, (block, page) in enumerate(zip(state['blocks'], pages, strict=True)):
            if self._pages.get(block, (None, 0))[0] != index:
                return False
            if self._page_prefixes.get(block, ())[:len(page)] != page:
                return False
            if rank is not None and self._page_dp.get(block) != rank:
                return False
            if expected_gens is not None and page_gen is not None and page_gen.get(block) != expected_gens[index]:
                return False
            if page_chain is not None:
                expected_chain = _page_chain_digest(parent, index, page)
                if page_chain.get(block) != expected_chain:
                    return False
                parent = expected_chain
        return True

    def _request_slot(self, req_id):
        """The slot a request owns now; None for one whose state has been saved, 0 for the only context."""
        if self._rows == 1 or not self._state_slots:
            return 0
        return next((slot for slot, (owner, _) in self._slot_owner.items() if owner == req_id), None)

    def import_request_state(self, req_id: str, payload: dict, dst_blocks) -> None:
        """Import logical KV spans and hybrid sequence state into destination physical blocks."""
        from opentsp_adapters.observer import HostExecutionGuard, check_host_state_transfer
        check_host_state_transfer('request state import')
        with self._lock:
            self._check()
            blocks = tuple(self._blocks(dst_blocks, destination=True))
            pos = int(payload['position'])
            prefix = tuple(payload['prefix'])
            needed = (pos + 15) // 16
            if len(blocks) < needed:
                raise AdmissionError('destination block list too short for imported request state')
            if pos < 1 or len(prefix) != pos:
                raise AdmissionError('imported request state does not match its token prefix')
            blocks = blocks[:needed]
            dp_size = getattr(self, '_dp_size', 1)
            target_dp = None
            if dp_size > 1:
                raw_dp = payload.get('dp_rank')
                if type(raw_dp) is not int or not (0 <= raw_dp < dp_size):
                    raise AdmissionError('imported DP request state requires a valid owning dp_rank')
                existing_dp = self._req_dp.get(req_id)
                if existing_dp is not None and existing_dp != raw_dp:
                    raise AdmissionError(f'request {req_id!r} already belongs to another DP rank')
                target_dp = raw_dp
            for owner, state in self._req_state.items():
                if owner != req_id and set(blocks) & set(state['blocks']) and self._holds(state):
                    raise AdmissionError(f'destination blocks hold the state of request {owner!r}')
            # A partial write reads the packed destination first. This read is part of the declared transfer.
            with HostExecutionGuard.allow_host_read('pd_request_import'):
                slot = 0 if self._rows == 1 else self._allocate_state_slot(req_id, {req_id})
                state = {'length': pos, 'sequence': payload.get('seq_state', {}), 'pages': {
                    key: [value for _, _, value in spans] for key, spans in payload['kv_blocks'].items()}}
                try:
                    if target_dp is None:
                        self._replica.import_request(state, blocks, slot)
                    else:
                        self._replica.import_request(state, blocks, slot, dp_shard=target_dp)
                except Exception:
                    if req_id not in self._req_state:
                        self._slot_owner.pop(slot, None)
                    raise
            page_chain = getattr(self, '_page_chain', None)
            page_gen = getattr(self, '_page_gen', None)
            parent = b''
            for idx in range(needed):
                committed = min(16, pos - idx * 16)
                seg = prefix[idx * 16 : idx * 16 + committed]
                blk = blocks[idx]
                self._pages[blk] = (idx, committed)
                self._page_prefixes[blk] = seg
                if page_chain is not None:
                    parent = _page_chain_digest(parent, idx, seg)
                    page_chain[blk] = parent
                if page_gen is not None:
                    self._page_gen_seq += 1
                    page_gen[blk] = self._page_gen_seq
                if target_dp is not None:
                    self._page_dp[blk] = target_dp
            if target_dp is not None:
                self._req_dp[req_id] = target_dp
            self._req_state[req_id] = {
                'prefix': prefix,
                'next_position': pos,
                'blocks': blocks,
                **({'block_gens': tuple(page_gen[b] for b in blocks)} if page_gen is not None else {}),
                **({'dp_rank': target_dp} if target_dp is not None else {}),
            }
            self._drop_unreachable_snapshots()
            if self._rows == 1:
                self._req_state = {req_id: self._req_state[req_id]}
                self._active = req_id
                self._next_position = pos
                self._prefix = prefix
            self._generation += 1

    def close(self):
        with self._lock:
            if self._closed:return
            self._closed=True
            cluster,self._cluster=self._cluster,None
            self._replica=self._embed=None
            if cluster is not None:cluster.close()


def make_chip(vllm_config):
    """SDK custom-chip factory, selected through additional_config.opentsp.chip."""
    from opentsp_vllm import options
    import torch
    selected=options.parse(vllm_config.additional_config)
    source=selected['weights'] or vllm_config.model_config.model
    if not selected['programs']:raise AdmissionError('compiled serving requires an ordinary bundle path in opentsp.programs')
    chip=CompiledChip(selected['programs'],source)
    config=vllm_config
    model_path=Path(config.model_config.model)
    if not model_path.is_dir() or not chip._model.matches(model_path):
        raise AdmissionError('compiled serving requires a matching local engine model configuration')
    length=config.model_config.max_model_len
    blocks=config.cache_config.num_gpu_blocks_override
    single_row = (chip._rows == 1)
    if (config.model_config.dtype != torch.float32 or type(config.scheduler_config.max_num_seqs) is not int or
            not 1 <= config.scheduler_config.max_num_seqs <= chip._rows or
            type(config.scheduler_config.max_num_batched_tokens) is not int or
            config.scheduler_config.max_num_batched_tokens < 1 or
            (single_row and (config.scheduler_config.max_num_seqs != 1 or config.scheduler_config.max_num_batched_tokens != 1)) or
            config.scheduler_config.async_scheduling or type(length) is not int or not 1 <= length <= chip.info.grid_c[0] or
            (single_row and config.cache_config.enable_prefix_caching) or type(blocks) is not int or
            not 1+(length+15)//16 <= blocks <= chip.info.num_blocks or selected['profile'] != chip._bundle.data['profile']):
        raise AdmissionError('compiled serving requires synchronous bounded row/token lanes, matching block pool/context/profile')
    # One engine step runs as several device steps of at most rows tokens (_partition_waves).
    chip._budget = 1 if single_row else config.scheduler_config.max_num_batched_tokens
    return chip


def _bundle_output_mode(options):
    if not options['programs']:
        return None  # make_chip refuses this configuration with a reason
    path = Path(options['programs'])
    return DeploymentManifest.read(path/'deployment.json' if path.is_dir() else path).data['output_mode']


# Tells the SDK before any request arrives whether the program returns tokens or logits.
make_chip.output_mode = _bundle_output_mode


def _scheduler_limits(options):
    """Sequences and tokens of one engine step: the program's rows of sequences; any token budget up to every row's
    whole context, run as device steps of at most rows tokens."""
    if not options['programs']:
        return 1, 1  # make_chip refuses this configuration with a reason
    path = Path(options['programs'])
    data = DeploymentManifest.read(path/'deployment.json' if path.is_dir() else path).data
    rows = int(data['rows'])
    if rows == 1:
        return 1, 1
    return rows, rows * int(data.get('capacity', {}).get('context', data['slots']))


# Tells the SDK the bounds of a step in place of its demo device's.
make_chip.scheduler_limits = _scheduler_limits


@contextmanager
def serialized_tokenizer(model_dir):
    """Keep a checkpoint's serialized CPU pipeline intact for the lifetime of vLLM.

    Opt in when the model's reference uses tokenizer.json directly. Some
    family-specific classes rebuild the pre-tokenizer with different rules.
    """
    import json
    import shutil
    import tempfile
    source = Path(model_dir)
    with tempfile.TemporaryDirectory(prefix='tspc-tokenizer-') as tmp:
        directory = Path(tmp)
        for name in ('tokenizer.json', 'config.json'):
            shutil.copyfile(source/name, directory/name)
        if (source/'chat_template.jinja').is_file():
            shutil.copyfile(source/'chat_template.jinja', directory/'chat_template.jinja')
        config = json.loads((source/'tokenizer_config.json').read_text())
        config['tokenizer_class'] = 'PreTrainedTokenizerFast'
        (directory/'tokenizer_config.json').write_text(json.dumps(config, ensure_ascii=False))
        yield directory


def engine_kwargs(bundle, model_dir, *, max_num_seqs=None, max_num_batched_tokens=None,
                  enable_prefix_caching=None, num_gpu_blocks=None):
    """Bounded actual-vLLM options for an existing bundle; creates no device."""
    from opentsp_vllm import options
    chip=CompiledChip(bundle,model_dir)
    context=min(chip.info.grid_c[0],max(options.CHOICES['max_context']))
    bucket=min(limit for limit in options.CHOICES['max_context'] if limit>=context)
    seqs = 1 if max_num_seqs is None else int(max_num_seqs)
    tokens = 1 if max_num_batched_tokens is None else int(max_num_batched_tokens)
    prefix = False if enable_prefix_caching is None else bool(enable_prefix_caching)
    blocks = (1 + (context + 15) // 16) if num_gpu_blocks is None else int(num_gpu_blocks)
    return {'dtype':'float32','max_model_len':context,'max_num_seqs':seqs,'max_num_batched_tokens':tokens,
            'block_size':16,'num_gpu_blocks_override':blocks,'enable_chunked_prefill':True,
            'enable_prefix_caching':prefix,'enforce_eager':True,
            'additional_config':{'opentsp':{'chip':'opentsp_adapters.compiled_chip:make_chip',
                'programs':str(Path(bundle).resolve()),'weights':str(Path(model_dir).resolve()),
                'max_context':bucket,'profile':chip._bundle.data['profile']}}}
