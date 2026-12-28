"""Requests that share an engine must not see each other, and each keeps its own sampling settings.

Part of compiler_serving_engines_check.py: real engines, real ISS, tokens from the independent eager reference.
Run alone against a finished --work directory with: serving_isolation.py WORK [chip|vllm|sglang|porbeagle ...]
"""

import asyncio
import importlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

PAIRS = 3
LONG, SHORT = 14, 8


def requests(vocab, seed=3):
    rng = np.random.default_rng(seed)
    return [[[int(v) for v in rng.integers(1, vocab - 1, 7)] for _ in range(2)] for _ in range(PAIRS)]


def reference(info, prompts, count):
    from opentsp_adapters.campaign_verify import eager_reference_generate_dense, eager_reference_generate_qwen35
    config = json.loads((Path(info["model"]) / "config.json").read_text())
    generate = eager_reference_generate_dense if config["model_type"] == "gpt2" else eager_reference_generate_qwen35
    return generate(info["model"], prompts, max_tokens=count)


def pairs(info, vocab):
    """Prompts and reference tokens of request pairs whose streams differ, so that a mix-up is visible."""
    result = []
    for a, b in requests(vocab):
        want_a, want_b = reference(info, [a], LONG)[0], reference(info, [b], SHORT)[0]
        assert len(set(want_a)) > 3 and want_a[:SHORT] != want_b, "the model is too uniform to show a mix-up"
        result.append((a, b, want_a, want_b))
    return result


def check_chip(bundles, work):
    """More live requests than state slots, one request per step; then a transfer between serving chips."""
    from opentsp_adapters.compiled_chip import CompiledChip
    from opentsp_vllm.contracts import PlanRequest
    from tspc.loader import AdmissionError
    info = bundles["qwen35_pp2"]
    chips = [CompiledChip(info["bundle"], info["model"]) for _ in range(2)]
    try:
        for chip in chips:
            chip.load_model(str(info["model"]))
        chip, other = chips
        count = chip._state_slots + 1
        prompts = [prompt for pair in requests(32) + requests(32, seed=4) for prompt in pair][:count]
        assert len(prompts) == count < chip.info.num_blocks, (count, chip.info.num_blocks)
        want = reference(info, prompts, 5)

        def step(chip, name, known, position, blocks):
            result = chip.step(chip.plan_step([PlanRequest(name, tuple(known), blocks, position, 1)]))
            if position == len(known) - 1:
                known.append(int(result.sampled_token_ids[0]))

        known, done = [list(prompt) for prompt in prompts], [0] * count
        live = range(count)
        for _ in range(len(prompts[0]) + 4):
            for i in live:
                step(chip, f"r{i}", known[i], done[i], [i + 1])
                done[i] += 1
        assert [known[i][7:] for i in live] == want, "interleaved requests changed each other"
        chip.release_requests([f"r{i}" for i in live])
        assert not chip._slot_owner and not chip._req_state

        # Two requests move to a chip that is already serving a third.
        a, b, resident = [list(prompt) for prompt in prompts[:3]]
        for i in range(7):
            step(other, "resident", resident, i, [3])
        payloads = []
        for name, tokens, block in (("a", a, 1), ("b", b, 2)):
            chip.zero_blocks([block])
            for i in range(7):
                step(chip, name, tokens, i, [block])
            payloads.append(chip.export_request_state(name))
        try:
            other.import_request_state("a", payloads[0], [3])
            raise AssertionError("an import replaced the pages of a live request")
        except AdmissionError:
            pass
        other.import_request_state("a", payloads[0], [1])
        other.import_request_state("b", payloads[1], [2])
        for i in range(7, 11):
            for name, tokens, block in (("a", a, 1), ("resident", resident, 3), ("b", b, 2)):
                step(other, name, tokens, i, [block])
        assert [tokens[7:] for tokens in (a, b, resident)] == want[:3], "a transfer changed another request"
        chip.zero_blocks([1])
        try:
            chip.export_request_state("a")
            raise AssertionError("exported the state of a request whose pages are gone")
        except AdmissionError:
            pass
        return {"interleaved": count, "transferred": 2, "state_slots": chip._state_slots}
    finally:
        for chip in chips:
            chip.close()


def check_vllm(bundles, work):
    from opentsp_adapters.compiled_chip import engine_kwargs
    from vllm import LLM, SamplingParams
    from vllm.exceptions import VLLMValidationError
    info = bundles["qwen35_pp2"]
    llm = LLM(model=str(info["model"]), **engine_kwargs(info["bundle"], info["model"], max_num_seqs=2,
                                                       max_num_batched_tokens=2, num_gpu_blocks=5))
    try:
        greedy = dict(temperature=0, ignore_eos=True)
        for a, b, want_a, want_b in pairs(info, 32):
            engine, out = llm.llm_engine, {}
            engine.add_request("a", {"prompt_token_ids": a}, SamplingParams(max_tokens=LONG, **greedy))
            steps = 0
            while engine.has_unfinished_requests():
                if steps == 8:
                    engine.add_request("b", {"prompt_token_ids": b}, SamplingParams(max_tokens=SHORT, **greedy))
                for item in engine.step():
                    out[item.request_id.split("-")[0]] = list(item.outputs[0].token_ids)
                steps += 1
            assert out == {"a": want_a, "b": want_b}, f"vLLM changed a request that shared the engine: {out}"
        a, _, want_a, _ = pairs(info, 32)[0]
        refused = []
        for name, change in dict(temperature=dict(temperature=1.0), frequency=dict(frequency_penalty=1.0),
                                 logprobs=dict(logprobs=2), logit_bias=dict(logit_bias={3: 5.0}),
                                 min_tokens=dict(min_tokens=2)).items():
            try:
                llm.generate([{"prompt_token_ids": a}], SamplingParams(**{**greedy, "max_tokens": 2, **change}),
                             use_tqdm=False)
                raise AssertionError(f"vLLM served {name}, which the program does not implement")
            except VLLMValidationError:
                refused.append(name)
            plain = llm.generate([{"prompt_token_ids": a}], SamplingParams(max_tokens=2, **greedy), use_tqdm=False)
            assert list(plain[0].outputs[0].token_ids) == want_a[:2], f"the engine did not survive {name}"
        return {"pairs": PAIRS, "refused": refused}
    finally:
        llm.llm_engine.engine_core.shutdown()


def check_sglang(bundles, work):
    from opentsp_adapters.sglang_backend import launch_sglang_engine
    info, results = bundles["qwen35_pp2"], {}
    greedy = dict(temperature=0.0, ignore_eos=True)
    with launch_sglang_engine(info["bundle"], info["model"]) as engine:
        async def one(prompt, count, delay=0.0):
            await asyncio.sleep(delay)
            out = await engine.async_generate(input_ids=[prompt], sampling_params={**greedy, "max_new_tokens": count})
            return out[0]["output_ids"]

        async def both(a, b, delay):
            return await asyncio.gather(one(a, LONG), one(b, SHORT, delay))

        for a, b, want_a, want_b in pairs(info, 32):
            engine.flush_cache()
            start = time.perf_counter()
            alone = engine.loop.run_until_complete(one(a, LONG))
            delay = (time.perf_counter() - start) * 0.45
            engine.flush_cache()
            got = engine.loop.run_until_complete(both(a, b, delay))
            assert alone == want_a and got == [want_a, want_b], f"SGLang changed a request that shared the engine: {got}"
        a, _, want_a, _ = pairs(info, 32)[0]
        results |= {"pairs": PAIRS, "refused": []}
        for name, change in dict(temperature=dict(temperature=1.0), frequency=dict(frequency_penalty=1.0),
                                 logit_bias=dict(logit_bias={"3": 5.0}), min_tokens=dict(min_new_tokens=2),
                                 regex=dict(regex="(t1 )+"), logprobs={}).items():
            try:
                engine.generate(input_ids=[a], sampling_params={**greedy, "max_new_tokens": 2, **change},
                                return_logprob=name == "logprobs")
                raise AssertionError(f"SGLang served {name}, which the program does not implement")
            except ValueError as error:
                assert "does not support" in str(error), error
                results["refused"].append(name)
            assert engine.loop.run_until_complete(one(a, 2)) == want_a[:2], f"the engine did not survive {name}"

    # A program that returns logits serves every sampling setting through SGLang's own sampler.
    info = bundles["dense_logits"]
    prompts = [[5, 9, 3, 7, 2], [6, 1, 30]]
    want = reference(info, prompts, 4)
    with launch_sglang_engine(info["bundle"], info["model"]) as engine:
        def generate(prompt, count=4, **change):
            return engine.generate(input_ids=[prompt], sampling_params={**greedy, "max_new_tokens": count, **change},
                                   return_logprob=True, top_logprobs_num=3)[0]
        plain = generate(prompts[0])
        assert plain["output_ids"] == want[0], (plain["output_ids"], want[0])
        for token, (logprob, reported, _), top in zip(plain["output_ids"], plain["meta_info"]["output_token_logprobs"],
                                                      plain["meta_info"]["output_top_logprobs"]):
            assert token == reported == top[0][1] and logprob == top[0][0] < 0
        assert generate(prompts[0], logit_bias={"11": 100.0})["output_ids"] == [11] * 4
        penalized = generate(prompts[0], count=8, frequency_penalty=2.0, presence_penalty=2.0)["output_ids"]
        assert len(set(penalized)) > len(set(generate(prompts[0], count=8)["output_ids"])), penalized
        hot = {tuple(generate(prompts[0], temperature=20.0)["output_ids"]) for _ in range(6)}
        assert len(hot) > 3, hot
        # An answer is as long as asked, or the request is refused: SGLang keeps two pages of the slots for itself.
        context = engine.get_server_info()["context_length"]
        for size in (5, 16, 17, 20):
            prompt, room = [index % 29 + 1 for index in range(size)], context - size
            assert len(generate(prompt, count=room)["output_ids"]) == room, (context, size)
        try:
            generate(prompt, count=context)
            raise AssertionError("SGLang accepted a request that its slots cannot hold")
        except ValueError as error:
            assert "context length" in str(error), error
        # Two requests in one batch keep their own settings.
        mixed = engine.generate(input_ids=prompts, sampling_params=[
            {**greedy, "max_new_tokens": 4}, {**greedy, "max_new_tokens": 4, "logit_bias": {"11": 100.0}}])
        assert [item["output_ids"] for item in mixed] == [want[0], [11] * 4], mixed
        # A grammar limits the tokens of its own request only.
        rules = [dict(regex="t(1|3)"), dict(ebnf='root ::= "t5"'), dict(regex="(t7)+")]
        free = dict(temperature=0.0, max_new_tokens=4)
        texts = [engine.generate(input_ids=[prompts[0]], sampling_params={**free, **rule})[0] for rule in rules]
        assert [item["text"].split() for item in texts[1:]] == [["t5"], ["t7"] * 4], texts
        assert texts[0]["text"].strip() in ("t1", "t3"), texts
        assert all(item["meta_info"]["finish_reason"]["type"] in ("stop", "length") for item in texts), texts
        beside = engine.generate(input_ids=prompts, sampling_params=[{**free, "ignore_eos": True}, {**free, **rules[2]}])
        assert [item["output_ids"] for item in beside] == [want[0], [7] * 4], beside
        try:
            engine.generate(input_ids=[prompts[0]], sampling_params={**greedy, "max_new_tokens": 1},
                            return_logprob=True, logprob_start_len=0)
            raise AssertionError("SGLang reported prompt logprobs the program does not compute")
        except ValueError as error:
            assert "prompt logprobs" in str(error), error
        results["sampled_streams"] = len(hot)
    return results


def check_porbeagle(bundles, work):
    from compiler_serving_engines_check import _ensure_executor_on_path, _verify_executor_origin
    exec_dir = _ensure_executor_on_path()
    import contract
    from engine import Engine
    from opentsp_adapters._serving_models import open_model
    from tspc.loader import DeploymentManifest
    from tspc_backend import TspcBackend, _replica_addresses
    for mod_name in ("contract", "engine", "tspc_backend"):
        _verify_executor_origin(sys.modules[mod_name], mod_name, exec_dir)
    info = bundles["qwen35_pp2"]
    manifest = DeploymentManifest.read(info["bundle"])
    resident, _ = open_model(info["model"]).residents(str(info["model"]), manifest.data)
    topology = manifest.topology()
    backends = [TspcBackend.from_deployment(manifest, resident, None, os.environ["OTS_ASM"],
                                            allocated_chips=range(topology["chips"]), topology=topology,
                                            snapshot_interval=1) for _ in range(2)]
    try:
        producer, consumer = backends
        plans = {}
        execute = producer.step

        def record(plan, *args, **kwargs):  # where the scheduler put each request
            ends, positions, _, blocks, slots, _ = _replica_addresses(plan, producer.info())
            for row, request in enumerate(plan.requests):
                length = int(positions[ends[row + 1] - 1]) + 1
                plans[int(request)] = dict(length=length, block_ids=blocks[row, :-(-length // 16)].tolist(),
                                           state_slot=int(slots[row]))
            return execute(plan, *args, **kwargs)

        producer.step = record

        def engine(backend):
            return Engine(backend, num_blocks=backend.info().tiers["device"].capacity_blocks, chunk=2, budget=4,
                          max_running=2, validate=True)

        moved = None
        for a, b, want_a, want_b in pairs(info, 32):
            for backend in backends:
                backend.reset()
            eng = engine(producer)
            eng.add(1, a, LONG)
            for _ in range(8):
                eng.step()
            eng.add(2, b, SHORT)
            eng.run()
            assert [eng.core.tokens(1)[-LONG:], eng.core.tokens(2)[-SHORT:]] == [want_a, want_b]

            # Request 1 moves into free blocks and a free slot of a backend that is decoding another request.
            eng = engine(consumer)
            eng.add(5, b, LONG)
            for _ in range(8):
                eng.step()
            state = producer.export_request_state(**plans[1])
            free = [consumer.info().tiers["device"].capacity_blocks - 1 - i for i in range(len(plans[1]["block_ids"]))]
            place = dict(block_ids=free, state_slot=consumer.info().state.state_slots - 1)
            consumer.import_request_state(state, **place)
            moved = consumer.export_request_state(length=plans[1]["length"], **place)["request"]
            for key, pages in state["request"]["pages"].items():
                assert any(page.any() for page in pages)
                assert [page.tobytes() for page in pages] == [page.tobytes() for page in moved["pages"][key]]
            assert all(value.tobytes() == moved["sequence"][key].tobytes()
                       for key, value in state["request"]["sequence"].items())
            eng.run()
            assert eng.core.tokens(5)[-LONG:] == reference(info, [b], LONG)[0], "a transfer changed another request"
        try:
            consumer.import_request_state(producer.export_request_state())
            raise AssertionError("a whole-replica import overwrote a serving replica")
        except contract.ContractError:
            pass
        return {"pairs": PAIRS, "transferred": PAIRS, "sequence_tensors": len(moved["sequence"])}
    finally:
        for backend in backends:
            backend.close()


CHECKS = {"chip": check_chip, "vllm": check_vllm, "sglang": check_sglang, "porbeagle": check_porbeagle}


def verify_isolation(bundles, work, names=CHECKS):
    return {name: CHECKS[name](bundles, work) for name in names}


if __name__ == "__main__":
    importlib.import_module("compiler_serving_engines_check")  # paths and engine environment
    work = Path(sys.argv[1])
    found = {"qwen35_pp2": {"bundle": work / "qwen35_pp2_bundle/deployment.json", "model": work / "q_model"},
             "dense_logits": {"bundle": work / "dense_logits_bundle/deployment.json", "model": work / "dense_gpt2_model"}}
    print(json.dumps(verify_isolation(found, work, sys.argv[2:] or CHECKS)))
