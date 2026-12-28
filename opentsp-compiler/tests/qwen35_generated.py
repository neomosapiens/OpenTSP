"""Independent campaign controls for the uncut PP16 decoder."""

import re


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def generated_trace(data):
    pipeline = data["decoder_pipeline"]
    stages = data["stages"]
    trace = pipeline["trace"]
    ranks = trace["ranks"]
    check(
        pipeline["version"] == 2
        and pipeline["config"]["ranks"] == pipeline["config"]["stages"] == 16
        and pipeline["config"]["policy"] == "device-resident"
        and not pipeline["config"]["owners"]
        and len(stages) == len(data["templates"]) == data["dp_replicas"] == 1
        and not data["boundaries"]
        and stages[0]["axes"] == [{"name": "tp", "size": 1}]
        and stages[0]["phys_chips"] == list(range(16))
        and [item["chip"] for item in ranks] == list(range(16))
        and trace["receive_count"] >= 15,
        "requires one synchronized PP16 system",
    )
    states = []
    layers = set()
    last = 0
    for rank in ranks:
        check(
            rank["first"] == last and rank["end"] > last and rank["compute"] > 0,
            "empty or discontinuous stage",
        )
        last = rank["end"]
        check(rank["reads"] == rank["writes"], "state crosses ranks")
        states.extend(rank["writes"])
        layers.update(int(m[1]) for w in rank["weights"] if (m := re.fullmatch(r"l(\d+)_.*", w)))
    expected = {
        f"l{i}_{s}"
        for i in range(24)
        for s in (("kpool", "vpool") if i % 4 == 3 else ("conv", "rec"))
    }
    check(
        layers == set(range(24)) and sorted(states) == sorted(expected),
        "incomplete layer or state coverage",
    )
    check(
        "wte" in ranks[0]["weights"] and "wte" in ranks[-1]["weights"], "embedding or head absent"
    )
    return {key: trace[key] for key in ("receive_sha256", "receive_count")}


def observed_links(stages, expected):
    check(len(stages) == 1, "host-forwarded launch")
    observed = stages[0].runtime.link_receipt
    check(observed is not None and observed == expected, "missing physical receive observation")
    return dict(observed)


def build():
    import argparse
    import json
    from pathlib import Path

    import torch
    from opentsp_adapters._serving_models import open_model
    from tspc import fx, pipeline
    from tspc.contracts import DeploymentConfig
    from tspc.decoder import DecoderSpec
    from tspc.model_binding import write_binding
    from opentsp_models.qwen3_5 import Step
    from tspc.quantized_checkpoint import QuantizedCheckpoint, package_metadata

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--logits", action="store_true")
    parser.add_argument(
        "--control",
        action="store_true",
        help="rename SSA values and compile PP15 on the wider profile",
    )
    args = parser.parse_args()
    policy = json.loads(args.policy.read_text())
    cp = QuantizedCheckpoint(args.model)
    package_metadata(args.model)
    model = open_model(args.model).spec
    check(
        cp.identity == policy["checkpoint_identity"]
        and policy["context"] == 32
        and model.layers == policy["layers"] == 24
        and model.vocab == 248320,
        "frozen checkpoint or source revision mismatch",
    )
    exceptions = {
        name: "f16"
        for name, item in cp.manifest["bindings"].items()
        if item["kind"] == "f16" and len(item["shape"]) == 2
    }
    check(exceptions == {"wte": "f16"} and model.tied, "wrong precision exceptions")
    decoder = DecoderSpec(
        model.layers,
        model.vocab,
        64,
        3,
        policy["context"],
        output_mode="full_logits" if args.logits else "greedy_id",
        derived_weights=("rope_cos_table", "rope_sin_table"),
    )
    step = Step(
        model,
        decoder.rows,
        decoder.slots // decoder.page_size,
        decoder.slots,
        decoder.sequence_slots,
        quantization=cp.spec,
        precision_exceptions=exceptions,
        input_mode="token_ids",
        context_bound=decoder.context,
        vocab_argmax=not args.logits,
    )
    types = {"i32": torch.int32, "f32": torch.float32, "f16": torch.float16, "i8": torch.int8}
    examples = [torch.empty(shape, dtype=types[t], device="meta") for _, shape, t, _ in step.specs]
    count = 15 if args.control else 16
    config = DeploymentConfig(
        profile="test/w16" if args.control else "test/w15", ranks=count, stages=count
    )
    options = dict(work_dir=args.work, config=config, decoder=decoder, weights=cp)
    if args.control:
        text = fx.module(
            step, step.specs, examples, name="independent", page_size=decoder.page_size
        )
        text, n = re.subn(r"%v(?=[0-9]+\b)", "%temporary", text)
        check(n > 0, "no renamed values")
        path = pipeline.compile_stablehlo(text, **options)
    else:
        path = pipeline.compile_fx(step, step.specs, examples, **options)
    data = json.loads(path.read_text())
    if not args.control:
        generated_trace(data)
    write_binding(args.work, data, model)
    print(path)


if __name__ == "__main__":
    build()
