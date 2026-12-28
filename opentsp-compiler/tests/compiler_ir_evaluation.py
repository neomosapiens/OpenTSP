"""Differential test plumbing for verified bytecode and logical tensor observations."""
from hashlib import sha256
import json
import os
import re
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def tensor(value):
    v = np.asarray(value)
    if v.dtype.kind in "OUS":
        # Object arrays store references. Transport individual values in
        # logical row order, including empty strings and embedded NULs.
        strings = []
        for item in v.flat:
            if isinstance(item, str):
                item = item.encode("utf-8")
            if not isinstance(item, bytes):
                raise TypeError("expected a string tensor member")
            strings.append(item.hex())
        return {"dtype": "string", "shape": list(v.shape), "strings": strings}
    return {"dtype": v.dtype.name, "shape": list(v.shape), "bytes": v.tobytes(order="C").hex()}


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def binary(args, source, fmt="onnx"):
    if isinstance(source, Path):
        ir = subprocess.check_output([args.driver, "--format=" + fmt, str(source)])
    else:
        ir = subprocess.check_output([args.driver, "--format=" + fmt], input=source)
    checked = subprocess.check_output([args.opt, "--tsp-semantics"], input=ir)
    bc = subprocess.check_output([args.opt, "--emit-bytecode"], input=checked)
    return checked.decode(), bc


def invoke(args, bc, feeds, root=".", preexec_fn=None, runner=None):
    if directory := os.environ.get("TSPC_IR1_OBSERVATIONS"):
        return replay(args, bc, feeds, root, preexec_fn, directory, runner=runner)
    if args.evaluator is None:
        # The historical consumer can only reverify the program.
        return subprocess.run([args.opt, "--verify-roundtrip"], input=bc, capture_output=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "feeds.json"
        path.write_text(json.dumps([tensor(v) for v in feeds]))
        cmd = [args.evaluator, str(path), str(root)]
        if runner is not None:
            return runner(cmd, input=bc)
        return subprocess.run(cmd, input=bc, capture_output=True, preexec_fn=preexec_fn)


def evidence(process, bc, feeds):
    """What a comparison states about the execution it judged: its program, its inputs and, in a replay, the record.

    The program and the inputs come from the caller, and the digest covers everything that the evaluator returned.
    """
    return dict(bytecode=sha256(bc).hexdigest(), inputs=digest([tensor(v) for v in feeds]),
                replay=getattr(process, "replay", None))


def replay(args, bc, feeds, root, preexec_fn, directory, runner=None):
    """Run only the verified successor while keeping IR-0 contract checks intact."""
    from uuid import uuid4
    mode = os.environ["TSPC_CHECK_MODE"]
    lowered = subprocess.run([args.opt, "--tsp-structure", "--emit-bytecode"], input=bc, capture_output=True)
    assert lowered.returncode == 0, lowered.stderr.decode()[:512]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "feeds.json"
        payload = [tensor(v) for v in feeds]
        path.write_text(json.dumps(payload))
        cmd = [args.evaluator, str(path), str(root)]
        if runner is not None:
            result = runner(cmd, input=lowered.stdout)
        else:
            result = subprocess.run(cmd, input=lowered.stdout, capture_output=True, preexec_fn=preexec_fn)
    # PyTorch writes a new random name into each decomposed export. It changes the digest of the source file, which
    # the program states, and nothing else. A second export can be compared without that one attribute.
    text = subprocess.run([args.opt], input=bc, capture_output=True, check=True).stdout.decode()
    program, stated = re.subn(r'\bsource = "[0-9a-f]{64}"', "", text)
    assert stated == 1, stated
    record = dict(code=result.returncode, mode=mode, source=sha256(bc).hexdigest(), program=digest(program),
                  structured=sha256(lowered.stdout).hexdigest(), feeds=digest(payload))
    if result.returncode == 0:
        data = json.loads(result.stdout)
        assert data["level"] == 1 and data["mode"] == mode, "did not observe active IR-1"
        record["parent"] = data["parent"]
        record["dispatch"] = data.pop("dispatch")
        record["trace"] = data["trace"]
        record["outputs"] = data["outputs"]
        record["state"] = data.get("state")
        assert all(r["provider"] == "mandatory" and not r["optional"]
                   for r in record["dispatch"] if mode == "mandatory")
    else:
        record["reason"] = result.stderr.decode()[:512]
    (Path(directory) / (uuid4().hex + ".json")).write_text(json.dumps(record))
    result.replay = digest(record)
    return result


def source_trace(model, feeds, *, observed=None, region_input=None):
    """Observe each source operator when it returns, including all dynamic body invocations."""
    from onnx.reference import ReferenceEvaluator

    trace = []

    def encode(value):
        if isinstance(value, list):
            return {"sequence": [encode(v) for v in value]}
        if value is None:
            return None
        result = tensor(value)
        assert result["dtype"] != "object"
        return result

    def decode(payload):
        if "sequence" in payload:
            return [decode(v) for v in payload["sequence"]]
        data = bytes.fromhex(payload["bytes"])
        return np.frombuffer(data, dtype=payload["dtype"]).reshape(payload["shape"]).copy()

    versions = {o.domain: o.version for o in model.opset_import}

    def half_exp(v):
        # Do not inherit the host vector library's half exp approximation.
        # The exhaustive domain test checks the rounding against scalar libm
        # and long double. All other arithmetic boundaries stay in binary16.
        return np.exp(v.astype(np.float64)).astype(np.float16)

    def observe(node):
        run = node.run

        scans = []
        if node.op_type == "Loop" and node.K:
            body = node._run_body

            def items(*args, **kwargs):
                outputs = body(*args, **kwargs)
                scans.append(outputs[-node.K:])
                return outputs

            node._run_body = items

        def record(*values, **kwargs):
            scans.clear()
            outputs = list(run(*values, **kwargs))
            if (not node.onnx_node.domain and node.op_type in ("Exp", "Softmax")
                    and values[0].dtype == np.float16):
                x = values[0]
                if node.op_type == "Exp":
                    outputs = [half_exp(x)]
                elif versions[""] >= 13 and x.size:
                    axis = node.axis
                    shifted = x - np.max(x, axis=axis, keepdims=True)
                    terms = half_exp(shifted)
                    outputs = [terms / np.sum(terms, axis=axis, keepdims=True)]
            # ONNX 1.23.2 uses vstack. It promotes scalar scan items to
            # columns and concatenates existing axes on higher-rank items.
            # A scan adds one axis to each actual body output instead.
            if scans:
                for k in range(node.K):
                    outputs[node.N + k] = np.stack([step[k] for step in scans])
            live = [(name, encode(v)) for name, v in zip(node.output, outputs) if name]
            assert len(live) == sum(bool(s) for s in node.output)
            # In the second replay only, downstream source nodes consume the
            # already checked, observed values. The source graph still controls
            # all bindings, argument order, captures and branching.
            if observed is not None:
                actual = observed[len(trace)]
                assert actual["op"] == node.op_type and len(actual["results"]) == len(live)
                slots = [j for j, name in enumerate(node.output) if name]
                for j, value in zip(slots, actual["results"], strict=True):
                    outputs[j] = decode(value)
            trace.append(dict(op=node.op_type, names=[s for s, _ in live], results=[v for _, v in live]))
            return tuple(outputs)
        return record

    def modifier(name, evaluator):
        run = evaluator.run

        def enter(outputs, values, *args, **kwargs):
            key, = evaluator.input_names
            assert list(values) == [key]
            incoming = encode(values[key])
            actual = region_input(dict(name=name, start=len(trace), inputs=[incoming]))
            if actual is not None:
                values = {key: decode(actual)}
            return run(outputs, values, *args, **kwargs)
        evaluator.run = enter

    def attach(evaluator):
        for node in evaluator.rt_nodes_:
            for attr in node.onnx_node.attribute:
                if attr.HasField("g"):
                    body = getattr(node, attr.name)
                    attach(body)
                    if region_input is not None and node.op_type == "FlexAttention":
                        modifier(attr.name, body)
            node.run = observe(node)

    evaluator = ReferenceEvaluator(model)
    attach(evaluator)
    outputs = evaluator.run(None, feeds)
    return trace, [encode(value) for value in outputs]
