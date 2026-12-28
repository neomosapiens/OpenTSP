"""Verify container inputs, nested optionals/sequences, SequenceMap, and fault boundaries on the ISS."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

import compiler_device_execution as d
from compiler_device_state import options
from compiler_onnx_import_check import model, tensor


def opt_tensor_info(name, dtype, shape):
    return h.make_value_info(name, h.make_optional_type_proto(h.make_tensor_type_proto(dtype, shape)))


def opt_seq_info(name, dtype, shape):
    return h.make_value_info(
        name, h.make_optional_type_proto(h.make_sequence_type_proto(h.make_tensor_type_proto(dtype, shape)))
    )


def seq_info(name, dtype, shape):
    return h.make_tensor_sequence_value_info(name, dtype, shape)


def approx(rtol=0, atol=0):
    def check(slot, actual, expected):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape, (
            slot,
            actual.dtype,
            expected.dtype,
            actual.shape,
            expected.shape,
        )
        if rtol == 0 and atol == 0 or np.issubdtype(expected.dtype, np.integer) or expected.dtype == np.bool_:
            np.testing.assert_array_equal(
                np.frombuffer(np.ascontiguousarray(actual).tobytes(order="C"), np.uint8),
                np.frombuffer(expected.tobytes(order="C"), np.uint8),
                err_msg=str(slot),
            )
        else:
            np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True)

    return check


def population():
    st_shape = {"success": 0, "invalid_shape": 2}
    st_cap = {"success": 0, "invalid_shape": 2, "capacity_exceeded": 3}
    st_all = {"success": 0, "index_out_of_range": 1, "invalid_shape": 2, "capacity_exceeded": 3}

    # 1. Optional<tensor<4xf32>> live present/absent and invalid header faults (code=2)
    then1 = h.make_graph(
        [h.make_node("OptionalGetElement", ["opt"], ["v"])],
        "get_opt",
        [],
        [tensor("v", [4], T.FLOAT)],
    )
    else1 = h.make_graph(
        [h.make_node("Constant", [], ["z"], value=nh.from_array(np.zeros(4, np.float32)))],
        "zero_opt",
        [],
        [tensor("z", [4], T.FLOAT)],
    )
    g1 = model(
        [
            h.make_node("OptionalHasElement", ["opt"], ["has"]),
            h.make_node("If", ["check_get"], ["val"], then_branch=then1, else_branch=else1),
        ],
        [opt_tensor_info("opt", T.FLOAT, [4]), tensor("check_get", [], T.BOOL)],
        [tensor("has", [], T.BOOL), tensor("val", [4], T.FLOAT)],
        version=18,
    )
    in_tree1 = [[2, 0, 1], [0, 1, 0], [0, 2, 0]]
    x1 = np.array([1.5, -2.5, 3.0, 4.25], np.float32)
    z1 = np.zeros(4, np.float32)
    samples1 = [
        ({"opt": np.int64(1), 0: x1, "check_get": np.array(True)}, dict(has=np.array(True), val=x1), 0, {}),
        ({"opt": np.int64(0), 0: z1, "check_get": np.array(False)}, dict(has=np.array(False), val=z1), 0, {}),
        ({"opt": np.int64(0), 0: z1, "check_get": np.array(True)}, dict(has=np.array(False), val=z1), 2, {}),
        ({"opt": np.int64(2), 0: x1, "check_get": np.array(False)}, dict(has=np.array(False), val=z1), 2, {}),
        ({"opt": np.int64(-1), 0: x1, "check_get": np.array(False)}, dict(has=np.array(False), val=z1), 2, {}),
    ]
    yield "optional-tensor-live-present-absent-and-fault", g1, approx(), st_shape, None, None, in_tree1, None, None, samples1

    # 2. Nested optional<sequence<tensor<3xi32>>> unwrap, identity, and header faults
    g2 = model(
        [
            h.make_node("Identity", ["opt_seq"], ["id_out"]),
            h.make_node("OptionalGetElement", ["id_out"], ["seq_out"]),
        ],
        [opt_seq_info("opt_seq", T.INT32, [3])],
        [opt_seq_info("id_out", T.INT32, [3]), seq_info("seq_out", T.INT32, [3])],
        version=18,
    )
    in_tree2 = [[2, 0, 1], [1, 1, 4], [0, 2, 0], [0, 3, 0], [0, 4, 0], [0, 5, 0]]
    out_tree2 = [[2, 0, 1], [1, 1, 4], [0, 2, 0], [0, 3, 0], [0, 4, 0], [0, 5, 0],
                 [1, 6, 4], [0, 7, 0], [0, 8, 0], [0, 9, 0], [0, 10, 0]]
    z2 = np.zeros(3, np.int32)
    a2 = np.array([1, 2, 3], np.int32)
    b2 = np.array([-4, 5, -6], np.int32)
    c2 = np.array([7, -8, 9], np.int32)

    def make_s2(pres, items):
        cnt = len(items)
        pad = [items[i] if i < cnt else z2 for i in range(4)]
        ins = {"opt_seq": np.int64(pres), 0: np.int64(cnt), 1: pad[0], 2: pad[1], 3: pad[2], 4: pad[3]}
        ref = {
            "id_out": np.int64(pres), 0: np.int64(cnt), 1: pad[0], 2: pad[1], 3: pad[2], 4: pad[3],
            "seq_out": np.int64(cnt), 5: pad[0], 6: pad[1], 7: pad[2], 8: pad[3],
        }
        inact = tuple(2 + i for i in range(cnt, 4)) + tuple(7 + i for i in range(cnt, 4))
        return ins, ref, inact

    samples2 = []
    for pres, items, code in (
        (1, [a2, b2, c2], 0),
        (1, [a2], 0),
        (1, [], 0),
        (0, [], 2),
        (1, [a2, b2, c2, a2], 0),
    ):
        ins, ref, inact = make_s2(pres, items)
        samples2.append((ins, ref, code, {"inactive_outputs": inact}))
    for bad_cnt, code in ((5, 3), (-1, 2)):
        ins, ref, _ = make_s2(1, [])
        ins[0] = np.int64(bad_cnt)
        samples2.append((ins, ref, code, {}))
    yield "optional-sequence-nested-unwrap-and-identity", g2, approx(), st_cap, 4, None, in_tree2, out_tree2, None, samples2

    # 3. SequenceMap over two dynamic-1D sequences + broadcast/length/capacity faults
    sm_body3 = h.make_graph(
        [h.make_node("Add", ["a", "b"], ["c"])],
        "add_pair",
        [tensor("a", ["A"], T.FLOAT), tensor("b", ["B"], T.FLOAT)],
        [tensor("c", ["C"], T.FLOAT)],
    )
    g3 = model(
        [h.make_node("SequenceMap", ["sa", "sb"], ["sc"], body=sm_body3)],
        [seq_info("sa", T.FLOAT, ["N"]), seq_info("sb", T.FLOAT, ["M"])],
        [seq_info("sc", T.FLOAT, ["K"])],
        version=18,
    )
    in_tree3 = [[1, 0, 4], [0, 1, 0], [0, 2, 0], [0, 3, 0], [0, 4, 0],
                [1, 5, 4], [0, 6, 0], [0, 7, 0], [0, 8, 0], [0, 9, 0]]
    out_tree3 = [[1, 0, 4], [0, 1, 0], [0, 2, 0], [0, 3, 0], [0, 4, 0]]
    in_dyn3 = {i: ([-1], 8) for i in (1, 2, 3, 4, 6, 7, 8, 9)}
    out_dyn3 = {i: ([-1], 8) for i in (1, 2, 3, 4)}
    z3 = np.zeros(0, np.float32)

    def make_s3(la, lb, *, hdr_a=None, hdr_b=None, ov=None, fault=False):
        ins = {"sa": np.int64(len(la) if hdr_a is None else hdr_a)}
        for i in range(4):
            ins[i] = la[i] if i < len(la) else z3
        ins["sb"] = np.int64(len(lb) if hdr_b is None else hdr_b)
        for i in range(4):
            ins[4 + i] = lb[i] if i < len(lb) else z3
        ref = {"sc": np.int64(len(la))}
        for i in range(4):
            ref[i] = (la[i] + lb[i]).astype(np.float32) if (not fault and i < len(la) and i < len(lb) and len(la) == len(lb)) else z3
        return ins, ref, tuple(1 + i for i in range(len(la), 4)), ov or {}

    la_ok = [np.arange(5, dtype=np.float32), np.array([2.0], np.float32), np.array([-1., 0., 1., 2.], np.float32)]
    lb_ok = [np.array([10.0], np.float32), np.array([3., 4., 5.], np.float32), np.array([0.5, 1.5, 2.5, 3.5], np.float32)]
    samples3 = []
    ins, ref, inact, _ = make_s3(la_ok, lb_ok)
    samples3.append((ins, ref, 0, {"inactive_outputs": inact}))
    ins, ref, inact, _ = make_s3([], [])
    samples3.append((ins, ref, 0, {"inactive_outputs": inact}))
    ins, ref, _, _ = make_s3(la_ok[:2], lb_ok, fault=True)
    samples3.append((ins, ref, 2, {}))
    ins, ref, _, _ = make_s3([np.ones(3, np.float32)], [np.ones(4, np.float32)], fault=True)
    samples3.append((ins, ref, 2, {}))
    ins, ref, _, _ = make_s3([np.ones(8, np.float32)], [np.ones(1, np.float32)], ov={1: (1, (9,))}, fault=True)
    samples3.append((ins, ref, 3, {"input_extent_overrides": {1: (1, (9,))}}))
    ins, ref, _, _ = make_s3([], [], hdr_a=5, hdr_b=5, fault=True)
    samples3.append((ins, ref, 3, {}))
    yield "sequence-map-two-sequences-and-mismatch-fault", g3, approx(1e-5, 1e-6), st_cap, 4, 8, in_tree3, out_tree3, (in_dyn3, out_dyn3), samples3

    # 4. SequenceMap with sequence<2D> + trailing tensor returning (Add, Shape) and overflow faults
    sm_body4 = h.make_graph(
        [h.make_node("Add", ["x", "bias"], ["y"]), h.make_node("Shape", ["x"], ["sh"])],
        "add_and_shape",
        [tensor("x", ["R", "C"], T.FLOAT), tensor("bias", ["B"], T.FLOAT)],
        [tensor("y", ["R", "C"], T.FLOAT), tensor("sh", [2], T.INT64)],
    )
    g4 = model(
        [h.make_node("SequenceMap", ["sx", "bias"], ["sy", "ssh"], body=sm_body4)],
        [seq_info("sx", T.FLOAT, ["R", "C"]), tensor("bias", ["B"], T.FLOAT)],
        [seq_info("sy", T.FLOAT, ["R", "C"]), seq_info("ssh", T.INT64, [2])],
        version=18,
    )
    in_tree4 = [[1, 0, 3], [0, 1, 0], [0, 2, 0], [0, 3, 0], [0, 4, 0]]
    out_tree4 = [[1, 0, 3], [0, 1, 0], [0, 2, 0], [0, 3, 0],
                 [1, 4, 3], [0, 5, 0], [0, 6, 0], [0, 7, 0]]
    in_dyn4 = {1: ([-1, -1], 8), 2: ([-1, -1], 8), 3: ([-1, -1], 8), 4: ([-1], 8)}
    out_dyn4 = {1: ([-1, -1], 64), 2: ([-1, -1], 64), 3: ([-1, -1], 64)}
    z4 = np.zeros((0, 0), np.float32)
    zs4 = np.zeros(2, np.int64)
    x4a = np.arange(6, dtype=np.float32).reshape(2, 3)
    x4b = np.array([[-1.], [2.], [5.], [8.]], np.float32)
    b4 = np.array([10., 20., 30.], np.float32)

    def make_s4(items, bias, extra=None):
        ins = {"sx": np.int64(len(items)), 0: items[0] if len(items) > 0 else z4,
               1: items[1] if len(items) > 1 else z4, 2: items[2] if len(items) > 2 else z4, "bias": bias}
        ref = {"sy": np.int64(len(items))}
        for i in range(3):
            ref[i] = (items[i] + bias).astype(np.float32) if i < len(items) and extra is None else z4
        ref["ssh"] = np.int64(len(items))
        for i in range(3):
            ref[3 + i] = np.array(items[i].shape, np.int64) if i < len(items) else zs4
        inact = tuple(1 + i for i in range(len(items), 3)) + tuple(5 + i for i in range(len(items), 3))
        return ins, ref, inact

    ins4, ref4, inact4 = make_s4([x4a, x4b], b4)
    samples4 = [(ins4, ref4, 0, {"inactive_outputs": inact4})]
    ins4n, ref4n, _ = make_s4([x4a], b4, extra=1)
    samples4.append((ins4n, ref4n, 2, {"input_extent_overrides": {1: (2, (-1, 3))}}))
    samples4.append((ins4n, ref4n, 3, {"input_extent_overrides": {1: (2, (2**40, 2**40))}}))
    yield "sequence-map-with-tensor-and-extract-shapes", g4, approx(), st_cap, 3, 8, in_tree4, out_tree4, (in_dyn4, out_dyn4), samples4

    # 5. Dynamic SequenceInsert -> SequenceErase -> SequenceAt + OOB and empty-erase faults
    then5 = h.make_graph(
        [h.make_node("SequenceErase", ["s", "rem"], ["erased"])],
        "direct_erase",
        [],
        [seq_info("erased", T.INT64, ["N"])],
    )
    else5 = h.make_graph(
        [
            h.make_node("SequenceInsert", ["s", "v", "ins"], ["s2"]),
            h.make_node("SequenceErase", ["s2", "rem"], ["s3"]),
        ],
        "insert_then_erase",
        [],
        [seq_info("s3", T.INT64, ["N"])],
    )
    g5 = model(
        [
            h.make_node("If", ["empty_erase"], ["out_seq"], then_branch=then5, else_branch=else5),
            h.make_node("SequenceAt", ["out_seq", "rd"], ["picked"]),
        ],
        [
            seq_info("s", T.INT64, ["N"]),
            tensor("v", ["M"], T.INT64),
            tensor("ins", [], T.INT64),
            tensor("rem", [], T.INT64),
            tensor("rd", [], T.INT64),
            tensor("empty_erase", [], T.BOOL),
        ],
        [seq_info("out_seq", T.INT64, ["N"]), tensor("picked", ["N"], T.INT64)],
        version=18,
    )
    in_tree5 = [[1, 0, 3], [0, 1, 0], [0, 2, 0], [0, 3, 0],
                [0, 4, 0], [0, 5, 0], [0, 6, 0], [0, 7, 0], [0, 8, 0]]
    out_tree5 = [[1, 0, 3], [0, 1, 0], [0, 2, 0], [0, 3, 0], [0, 4, 0]]
    in_dyn5 = {1: ([-1], 6), 2: ([-1], 6), 3: ([-1], 6), 4: ([-1], 6)}
    out_dyn5 = {1: ([-1], 6), 2: ([-1], 6), 3: ([-1], 6), 4: ([-1], 6)}
    z5 = np.zeros(0, np.int64)
    s5_items = [np.array([10, 20], np.int64), np.array([30, 40, 50], np.int64)]
    v5 = np.array([60, 70, 80, 90], np.int64)
    samples5 = []
    for items, ins_p, rem_p, rd_p, empty_flag, code in (
        (s5_items, 0, 2, 0, False, 0),
        (s5_items, 1, 0, -1, False, 0),
        (s5_items, 2, 1, 1, False, 0),
        (s5_items, -1, -2, -2, False, 0),
        (s5_items, 3, 0, 0, False, 1),
        (s5_items, -4, 0, 0, False, 1),
        (s5_items, 0, 3, 0, False, 1),
        (s5_items, 0, -4, 0, False, 1),
        (s5_items, 0, 0, 2, False, 1),
        (s5_items, 0, 0, -3, False, 1),
        ([], 0, 0, 0, True, 1),
    ):
        ins = {"s": np.int64(len(items)), 0: items[0] if len(items) > 0 else z5,
               1: items[1] if len(items) > 1 else z5, 2: items[2] if len(items) > 2 else z5,
               "v": v5, "ins": np.int64(ins_p), "rem": np.int64(rem_p), "rd": np.int64(rd_p),
               "empty_erase": np.array(empty_flag)}
        if code == 0:
            seq_work = list(items)
            seq_work.insert(ins_p if ins_p >= 0 else len(seq_work) + ins_p, v5)
            del seq_work[rem_p if rem_p >= 0 else len(seq_work) + rem_p]
            picked = seq_work[rd_p]
            ref = {"out_seq": np.int64(len(seq_work)), 0: seq_work[0], 1: seq_work[1], 2: z5, "picked": picked}
            inact = (3,)
        else:
            ref = {"out_seq": np.int64(0), 0: z5, 1: z5, 2: z5, "picked": z5}
            inact = ()
        samples5.append((ins, ref, code, {"inactive_outputs": inact}))
    yield "sequence-dynamic-insert-erase-at-and-bounds", g5, approx(), st_all, 3, 6, in_tree5, out_tree5, (in_dyn5, out_dyn5), samples5

    # 6. Unranked sequence<tensor<*xf32>> Identity + SequenceInsert + rank fault
    g6 = model(
        [h.make_node("Identity", ["s"], ["s1"]), h.make_node("SequenceInsert", ["s1", "v"], ["out"])],
        [seq_info("s", T.FLOAT, None), tensor("v", ["K"], T.FLOAT)],
        [seq_info("out", T.FLOAT, None)],
        version=18,
    )
    in_tree6 = [[1, 0, 4], [0, 1, 0], [0, 2, 0], [0, 3, 0], [0, 4, 0], [0, 5, 0]]
    out_tree6 = [[1, 0, 5], [0, 1, 0], [0, 2, 0], [0, 3, 0], [0, 4, 0], [0, 5, 0]]
    in_dyn6 = {**{i: (("unranked", 4), 8) for i in (1, 2, 3, 4)}, 5: ([-1], 8)}
    out_dyn6 = {i: (("unranked", 4), 8) for i in (1, 2, 3, 4, 5)}
    z6 = np.zeros((0,), np.float32)
    s6 = [
        np.array(1.5, np.float32),
        np.array([2.0, -3.0, 4.0], np.float32),
        np.array([[1.0, 2.0], [3.0, 4.0]], np.float32),
        np.array([[[[5.0, 6.0], [7.0, 8.0]]]], np.float32),
    ]
    v6 = np.array([9.0, 10.0], np.float32)
    out6 = [*s6, v6]
    ins6 = {"s": np.int64(4), 0: s6[0], 1: s6[1], 2: s6[2], 3: s6[3], "v": v6}
    ref6 = {"out": np.int64(5), 0: out6[0], 1: out6[1], 2: out6[2], 3: out6[3], 4: out6[4]}
    samples6 = [
        (ins6, ref6, 0, {}),
        ({**ins6, 0: z6}, ref6, 3, {"input_extent_overrides": {1: (5, (1, 1, 1, 1, 1))}}),
        ({**ins6, 0: z6}, ref6, 2, {"input_extent_overrides": {1: (-1, ())}}),
    ]
    yield "sequence-unranked-identity-and-insert", g6, approx(), st_cap, 4, 8, in_tree6, out_tree6, (in_dyn6, out_dyn6), samples6

    # 7. Loop carrying optional<sequence<tensor<f32>>> appending mixed-rank slices + trip capacity check
    then7 = h.make_graph(
        [h.make_node("OptionalGetElement", ["opt_carry"], ["unw"])],
        "unwrap_carry",
        [],
        [seq_info("unw", T.FLOAT, [])],
    )
    else7 = h.make_graph(
        [
            h.make_node("Constant", [], ["z0"], value=nh.from_array(np.array(0.0, np.float32))),
            h.make_node("SequenceConstruct", ["z0"], ["init_s"]),
        ],
        "init_absent",
        [],
        [seq_info("init_s", T.FLOAT, [])],
    )
    loop7 = h.make_graph(
        [
            h.make_node("OptionalHasElement", ["opt_carry"], ["has"]),
            h.make_node("If", ["has"], ["cur_seq"], then_branch=then7, else_branch=else7),
            h.make_node("Constant", [], ["vals"], value=nh.from_array(np.array([1., 2., 3., 4., 5.], np.float32))),
            h.make_node("Constant", [], ["zero"], value=nh.from_array(np.array([0], np.int64))),
            h.make_node("Constant", [], ["one"], value=nh.from_array(np.array(1, np.int64))),
            h.make_node("Add", ["iter", "one"], ["end"]),
            h.make_node("Unsqueeze", ["end", "zero"], ["end_1d"]),
            h.make_node("Slice", ["vals", "zero", "end_1d"], ["row"]),
            h.make_node("SequenceInsert", ["cur_seq", "row"], ["next_seq"]),
            h.make_node("Identity", ["cond_in"], ["cond_out"]),
        ],
        "loop_opt_seq",
        [tensor("iter", [], T.INT64), tensor("cond_in", [], T.BOOL), opt_seq_info("opt_carry", T.FLOAT, [])],
        [tensor("cond_out", [], T.BOOL), seq_info("next_seq", T.FLOAT, [])],
    )
    g7 = model(
        [h.make_node("Loop", ["trips", "go", "opt_seq"], ["seq_out"], body=loop7)],
        [tensor("trips", [], T.INT64), tensor("go", [], T.BOOL), opt_seq_info("opt_seq", T.FLOAT, [])],
        [seq_info("seq_out", T.FLOAT, None)],
        version=18,
    )
    in_tree7 = [[0, 0, 0], [0, 1, 0], [2, 2, 1], [1, 3, 4], [0, 4, 0], [0, 5, 0], [0, 6, 0], [0, 7, 0]]
    out_tree7 = [[1, 0, 8], *[[0, i + 1, 0] for i in range(8)]]
    out_dyn7 = {i: (("unranked", 4), 5) for i in range(1, 9)}
    z7_in = np.array(0.0, np.float32)
    z7_out = np.zeros(0, np.float32)

    def make_s7(trips, init_opt, code=0):
        pres = 0 if init_opt is None else 1
        items_in = [] if init_opt is None else init_opt
        ins = {"trips": np.int64(trips), "go": np.array(True), "opt_seq": np.int64(pres),
               0: np.int64(len(items_in)),
               1: items_in[0] if len(items_in) > 0 else z7_in, 2: items_in[1] if len(items_in) > 1 else z7_in,
               3: items_in[2] if len(items_in) > 2 else z7_in, 4: items_in[3] if len(items_in) > 3 else z7_in}
        if code == 0:
            res_items = ([np.array(0.0, np.float32)] if init_opt is None else list(init_opt)) + [
                np.arange(1, i + 2, dtype=np.float32) for i in range(trips)
            ] if trips > 0 else list(items_in)
            ref = {"seq_out": np.int64(len(res_items))}
            for i in range(8):
                ref[i] = res_items[i] if i < len(res_items) else z7_out
            inact = tuple(1 + i for i in range(len(res_items), 8))
        else:
            ref = {"seq_out": np.int64(0), **{i: z7_out for i in range(8)}}
            inact = ()
        return ins, ref, code, {"inactive_outputs": inact}

    samples7 = [
        make_s7(3, None, 0),
        make_s7(2, [np.array(9.0, np.float32)], 0),
        make_s7(0, [np.array(9.0, np.float32)], 0),
        make_s7(5, [np.array(9.0, np.float32)], 3),
    ]
    yield "loop-optional-sequence-mixed-rank-carry", g7, approx(), st_cap, 4, None, in_tree7, out_tree7, (None, out_dyn7), samples7

    # 8. Direct SequenceMap vs expanded SequenceLength+SequenceEmpty+Loop equivalence
    sm8 = h.make_graph(
        [h.make_node("Add", ["x", "bias"], ["y"])],
        "sm_add",
        [tensor("x", ["N"], T.FLOAT), tensor("bias", ["M"], T.FLOAT)],
        [tensor("y", ["K"], T.FLOAT)],
    )
    loop8 = h.make_graph(
        [
            h.make_node("SequenceAt", ["sx", "iter"], ["xi"]),
            h.make_node("Add", ["xi", "bias"], ["yi"]),
            h.make_node("SequenceInsert", ["acc", "yi"], ["next_acc"]),
            h.make_node("Identity", ["cond_in"], ["cond_out"]),
        ],
        "loop_add",
        [tensor("iter", [], T.INT64), tensor("cond_in", [], T.BOOL), seq_info("acc", T.FLOAT, ["K"])],
        [tensor("cond_out", [], T.BOOL), seq_info("next_acc", T.FLOAT, ["K"])],
    )
    g8 = model(
        [
            h.make_node("SequenceMap", ["sx", "bias"], ["sy_direct"], body=sm8),
            h.make_node("SequenceLength", ["sx"], ["n"]),
            h.make_node("Constant", [], ["go"], value=nh.from_array(np.array(True))),
            h.make_node("SequenceEmpty", [], ["empty_acc"], dtype=T.FLOAT),
            h.make_node("Loop", ["n", "go", "empty_acc"], ["sy_loop"], body=loop8),
        ],
        [seq_info("sx", T.FLOAT, ["N"]), tensor("bias", ["M"], T.FLOAT)],
        [seq_info("sy_direct", T.FLOAT, ["K"]), seq_info("sy_loop", T.FLOAT, ["K"])],
        version=18,
    )
    in_tree8 = [[1, 0, 3], [0, 1, 0], [0, 2, 0], [0, 3, 0], [0, 4, 0]]
    out_tree8 = [[1, 0, 3], [0, 1, 0], [0, 2, 0], [0, 3, 0],
                 [1, 4, 3], [0, 5, 0], [0, 6, 0], [0, 7, 0]]
    in_dyn8 = {1: ([-1], 6), 2: ([-1], 6), 3: ([-1], 6), 4: ([-1], 6)}
    out_dyn8 = {i: ([-1], 6) for i in (1, 2, 3, 5, 6, 7)}
    z8 = np.zeros(0, np.float32)
    b8 = np.array([10.0], np.float32)
    s8_items = [np.array([1., 2.], np.float32), np.array([3., 4., 5., 6.], np.float32)]
    ins8 = {"sx": np.int64(2), 0: s8_items[0], 1: s8_items[1], 2: z8, "bias": b8}
    y8 = [a + b8 for a in s8_items]
    ref8 = {"sy_direct": np.int64(2), 0: y8[0], 1: y8[1], 2: z8,
            "sy_loop": np.int64(2), 3: y8[0], 4: y8[1], 5: z8}
    inact8 = (3, 7)
    yield "sequence-map-expanded-loop-invariance", g8, approx(1e-5, 1e-6), st_all, 3, 6, in_tree8, out_tree8, (in_dyn8, out_dyn8), [(ins8, ref8, 0, {"inactive_outputs": inact8})]


def check(item):
    name, graph, comp, codes, seq_cap, elem_cap, in_tree, out_tree, dyn_pair, samples = item
    onnx.checker.check_model(graph, full_check=True)
    blob = graph.SerializeToString(deterministic=True)
    in_dyn, out_dyn = dyn_pair if dyn_pair else (None, None)
    rows = []
    for profile in d.PROFILES:
        for mode in ("mandatory", "selected"):
            row = dict(
                id=f"{name}/{profile}/{mode}",
                source=d.digest(blob),
                calls=[
                    dict(
                        required=code,
                        feeds=[d.digest(v.tobytes()) for v in data.values()],
                        expected=[] if code else [
                            d.digest(v.tobytes())
                            for i, v in enumerate(ref.values())
                            if i not in extra.get("inactive_outputs", ())
                        ],
                    )
                    for data, ref, code, extra in samples
                ],
            )
            try:
                elf, manifest, info = d.compile_program(
                    args,
                    profile,
                    mode,
                    blob,
                    sequence_capacity=seq_cap,
                    element_capacity=elem_cap,
                )
                row.update(info)
                for (data, ref, code, extra), entry in zip(samples, row["calls"], strict=True):
                    inact = set(extra.get("inactive_outputs", ()))
                    port_records = [None] * (len(ref) - len(inact))
                    active_idx = [i for i in range(len(ref)) if i not in inact]
                    active_keys = [list(ref.keys())[i] for i in active_idx]

                    def record_compare(slot, actual, expected, entry=entry, port_records=port_records, active_keys=active_keys):
                        comp(slot, actual, expected)
                        idx = active_keys.index(slot)
                        rec = dict(
                            name=str(slot),
                            max_abs=float(np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64))))
                            if actual.size
                            else 0.0,
                            reference=expected.tobytes().hex(),
                            execution=actual.tobytes().hex(),
                            dtype=actual.dtype.str,
                        )
                        port_records[idx] = rec
                        if idx == 0:
                            entry.update(
                                max_abs=rec["max_abs"],
                                reference=rec["reference"],
                                execution=rec["execution"],
                                dtype=rec["dtype"],
                            )

                    result = d.execute(
                        profile,
                        elf,
                        manifest,
                        data,
                        ref,
                        code,
                        codes,
                        out_dyn,
                        comparator=record_compare,
                        output_tree=out_tree,
                        input_tree=in_tree,
                        input_dynamic=in_dyn,
                        input_extent_overrides=extra.get("input_extent_overrides"),
                        inactive_outputs=extra.get("inactive_outputs", ()),
                    )
                    entry["ports"] = [] if code else port_records
                    entry.update(cycles=result["cycles"], observed=result.get("observed", []), status=result["status"])
                    if name == "sequence-map-expanded-loop-invariance" and not code:
                        assert entry["ports"][0]["execution"] == entry["ports"][3]["execution"]
                        assert entry["ports"][1]["execution"] == entry["ports"][4]["execution"]
                        assert entry["ports"][2]["execution"] == entry["ports"][5]["execution"]
            except (AssertionError, RuntimeError, KeyError, ValueError) as exc:
                row["failure"] = str(exc)[:700]
            rows.append(row)
    if all("failure" not in r for r in rows):
        ref_obs = [c.get("observed") for c in rows[0]["calls"]]
        for r in rows[1:]:
            assert [c.get("observed") for c in r["calls"]] == ref_obs, (name, r["id"])
    return rows


if __name__ == "__main__":
    args = options()
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = [row for result in pool.map(check, list(population())) for row in result]
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    assert len({r["id"] for r in rows}) == len(rows) == 8 * d.VARIANTS_PER_CASE, len(rows)
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
    assert all(c["cycles"] > 0 for r in rows for c in r["calls"])
