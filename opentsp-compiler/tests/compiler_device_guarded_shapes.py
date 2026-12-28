"""Exercise Scan carry invariance, constant-branch pruning, and guarded runtime shape specialization."""
import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor


def ints(*values):
    return np.array(values, dtype=np.int64)


def scan_carry_graph():
    body = h.make_graph(
        [
            h.make_node("Unsqueeze", ["step", "ax_neg"], ["col"]),
            h.make_node("Mul", ["carry", "col"], ["scaled"]),
            h.make_node("Transpose", ["scaled"], ["scaled_t"], perm=[1, 0]),
            h.make_node("MatMul", ["scaled_t", "col"], ["ret_col"]),
            h.make_node("Squeeze", ["ret_col", "ax_neg"], ["ret"]),
            h.make_node("Sub", ["step", "ret"], ["diff"]),
            h.make_node("Unsqueeze", ["diff", "ax_pos"], ["diff_row"]),
            h.make_node("MatMul", ["col", "diff_row"], ["delta"]),
            h.make_node("Add", ["scaled", "delta"], ["next_carry"]),
            h.make_node("MatMul", ["next_carry", "col"], ["y_col"]),
            h.make_node("Squeeze", ["y_col", "ax_neg"], ["y"]),
        ],
        "scan_body",
        [tensor("carry", None), tensor("step", [2])],
        [tensor("next_carry", None), tensor("y", None)],
    )
    return model(
        [
            h.make_node("Constant", [], ["one"], value_ints=[1]),
            h.make_node("Constant", [], ["ax_neg"], value_ints=[-1]),
            h.make_node("Constant", [], ["ax_pos"], value_ints=[-2]),
            h.make_node("Shape", ["x"], ["sx"]),
            h.make_node("Div", ["sx", "one"], ["cols"]),
            h.make_node("Concat", ["cols", "cols"], ["state_shape"], axis=0),
            h.make_node("ConstantOfShape", ["state_shape"], ["init"], value=nh.from_array(np.array([0.5], np.float32))),
            h.make_node("Scan", ["init", "seq"], ["final", "hist"], num_scan_inputs=1, body=body),
        ],
        [tensor("x", [2]), tensor("seq", [3, 2])],
        [tensor("final", [2, 2]), tensor("hist", [3, 2])],
        version=18,
    )


def center_crop_pad_graph(x_shape, out_shape, axes=None):
    consts = [h.make_node("Constant", [], ["k2"], value=nh.from_array(np.array([2], np.int64)))]
    nodes = [h.make_node("Shape", ["x"], ["x_sh_all"])]
    if axes is not None:
        consts.append(h.make_node("Constant", [], ["axes"], value_ints=list(axes)))
        nodes.append(h.make_node("Gather", ["x_sh_all", "axes"], ["x_sh"], axis=0))
    else:
        nodes.append(h.make_node("Identity", ["x_sh_all"], ["x_sh"]))
    nodes += [
        h.make_node("Max", ["x_sh", "shape"], ["padded_sh"]),
        h.make_node("Sub", ["padded_sh", "x_sh"], ["pad_amt"]),
        h.make_node("Div", ["pad_amt", "k2"], ["pad_l"]),
        h.make_node("Sub", ["pad_amt", "pad_l"], ["pad_r"]),
        h.make_node("Concat", ["pad_l", "pad_r"], ["pads"], axis=0),
        h.make_node("Pad", ["x", "pads"] + (["" , "axes"] if axes is not None else []), ["padded"], mode="constant"),
        h.make_node("Shape", ["padded"], ["p_sh_all"]),
    ]
    if axes is not None:
        nodes.append(h.make_node("Gather", ["p_sh_all", "axes"], ["p_sh"], axis=0))
    else:
        nodes.append(h.make_node("Identity", ["p_sh_all"], ["p_sh"]))
    nodes += [
        h.make_node("Sub", ["p_sh", "shape"], ["sh_diff"]),
        h.make_node("Div", ["sh_diff", "k2"], ["starts"]),
        h.make_node("Add", ["starts", "shape"], ["ends"]),
        h.make_node("Slice", ["padded", "starts", "ends"] + (["axes"] if axes is not None else []), ["y"]),
    ]
    shape_len = len(axes) if axes is not None else len(x_shape)
    return model(consts + nodes, [tensor("x", x_shape), tensor("shape", [shape_len], T.INT64)], [tensor("y", out_shape)], version=18)


def affine_grid_graph(theta_shape, size_len, grid_shape, align_corners=1):
    dim_split_then = h.make_graph(
        [
            h.make_node("Split", ["size"], ["N_t", "C_t", "H_t", "W_t"], num_outputs=4),
            h.make_node("Identity", ["one_1d"], ["D_t"]),
        ],
        "split_then",
        [],
        [tensor(k, None, T.INT64) for k in ("N_t", "C_t", "D_t", "H_t", "W_t")],
    )
    dim_split_else = h.make_graph(
        [h.make_node("Split", ["size"], ["N_e", "C_e", "D_e", "H_e", "W_e"], num_outputs=5)],
        "split_else",
        [],
        [tensor(k, None, T.INT64) for k in ("N_e", "C_e", "D_e", "H_e", "W_e")],
    )
    theta_then = h.make_graph(
        [
            h.make_node("Constant", [], ["g_idx_6"], value_ints=[0, 1, 2, 0, 1, 2]),
            h.make_node("Constant", [], ["sh_23"], value_ints=[2, 3]),
            h.make_node("Reshape", ["g_idx_6", "sh_23"], ["g_idx_23"]),
            h.make_node("Concat", ["N", "sh_23"], ["sh_N23"], axis=0),
            h.make_node("Expand", ["g_idx_23", "sh_N23"], ["g_idx_N23"]),
            h.make_node("GatherElements", ["theta", "g_idx_N23"], ["thetaN23"], axis=2),
            h.make_node("Split", ["thetaN23"], ["r1", "r2"], axis=1, num_outputs=2),
            h.make_node("Squeeze", ["r1"], ["r1_"]),
            h.make_node("Squeeze", ["r2"], ["r2_"]),
            h.make_node("Split", ["r1_"], ["r11", "r12", "t1"], axis=1, num_outputs=3),
            h.make_node("Split", ["r2_"], ["r21", "r22", "t2"], axis=1, num_outputs=3),
            h.make_node("Shape", ["r21"], ["r11_sh"]),
            h.make_node("ConstantOfShape", ["r11_sh"], ["fz_raw"]),
            h.make_node("CastLike", ["fz_raw", "theta"], ["fz"]),
            h.make_node("Add", ["fz", "one_f"], ["f1"]),
            h.make_node("Concat", ["r11", "r12", "fz", "t1"], ["R1"], axis=1),
            h.make_node("Concat", ["r21", "r22", "fz", "t2"], ["R2"], axis=1),
            h.make_node("Concat", ["fz", "fz", "f1", "fz"], ["R3"], axis=1),
            h.make_node("Unsqueeze", ["R1", "one_1d"], ["R1_"]),
            h.make_node("Unsqueeze", ["R2", "one_1d"], ["R2_"]),
            h.make_node("Unsqueeze", ["R3", "one_1d"], ["R3_"]),
            h.make_node("Concat", ["R1_", "R2_", "R3_"], ["theta_t"], axis=1),
        ],
        "theta_then",
        [],
        [tensor("theta_t", None)],
    )
    theta_else = h.make_graph(
        [h.make_node("Identity", ["theta"], ["theta_e"])],
        "theta_else",
        [],
        [tensor("theta_e", None)],
    )
    d_eq_then = h.make_graph([h.make_node("Identity", ["zero_f"], ["sd_et"])], "d_eq_then", [], [tensor("sd_et", None)])
    d_eq_else = h.make_graph(
        [h.make_node("Div", ["two_f", "Df_m1"], ["sd_ee"])], "d_eq_else", [], [tensor("sd_ee", None)]
    )
    ac_then = h.make_graph(
        [
            h.make_node("Div", ["two_f", "D_f"], ["sd_t"]),
            h.make_node("Div", ["two_f", "H_f"], ["sh_t"]),
            h.make_node("Div", ["two_f", "W_f"], ["sw_t"]),
            h.make_node("Div", ["sd_t", "two_f"], ["sd_h"]),
            h.make_node("Add", ["minus_one_f", "sd_h"], ["st_d_t"]),
            h.make_node("Div", ["sh_t", "two_f"], ["sh_h"]),
            h.make_node("Add", ["minus_one_f", "sh_h"], ["st_h_t"]),
            h.make_node("Div", ["sw_t", "two_f"], ["sw_h"]),
            h.make_node("Add", ["minus_one_f", "sw_h"], ["st_w_t"]),
        ],
        "ac_then",
        [],
        [tensor(k, None) for k in ("st_d_t", "sd_t", "st_h_t", "sh_t", "st_w_t", "sw_t")],
    )
    ac_else = h.make_graph(
        [
            h.make_node("Sub", ["D_f", "one_f"], ["Df_m1"]),
            h.make_node("Sub", ["H_f", "one_f"], ["Hf_m1"]),
            h.make_node("Sub", ["W_f", "one_f"], ["Wf_m1"]),
            h.make_node("Equal", ["D", "one"], ["d_is_one"]),
            h.make_node("If", ["d_is_one"], ["sd_e"], then_branch=d_eq_then, else_branch=d_eq_else),
            h.make_node("Div", ["two_f", "Hf_m1"], ["sh_e"]),
            h.make_node("Div", ["two_f", "Wf_m1"], ["sw_e"]),
            h.make_node("Identity", ["minus_one_f"], ["st_d_e"]),
            h.make_node("Identity", ["minus_one_f"], ["st_h_e"]),
            h.make_node("Identity", ["minus_one_f"], ["st_w_e"]),
        ],
        "ac_else",
        [],
        [tensor(k, None) for k in ("st_d_e", "sd_e", "st_h_e", "sh_e", "st_w_e", "sw_e")],
    )
    out_then = h.make_graph(
        [
            h.make_node("Squeeze", ["grid_3d", "one_1d"], ["grid_sq"]),
            h.make_node("Slice", ["grid_sq", "zero_1d", "two_1d", "three_1d"], ["grid_t"]),
        ],
        "out_then",
        [],
        [tensor("grid_t", None)],
    )
    out_else = h.make_graph([h.make_node("Identity", ["grid_3d"], ["grid_e"])], "out_else", [], [tensor("grid_e", None)])

    nodes = [
        h.make_node("Constant", [], ["one"], value_int=1),
        h.make_node("Constant", [], ["two"], value_int=2),
        h.make_node("Constant", [], ["zero"], value_int=0),
        h.make_node("Constant", [], ["four"], value_int=4),
        h.make_node("Constant", [], ["one_1d"], value_ints=[1]),
        h.make_node("Constant", [], ["zero_1d"], value_ints=[0]),
        h.make_node("Constant", [], ["two_1d"], value_ints=[2]),
        h.make_node("Constant", [], ["three_1d"], value_ints=[3]),
        h.make_node("Constant", [], ["five_1d"], value_ints=[5]),
        h.make_node("Constant", [], ["minus_one"], value_int=-1),
        h.make_node("Constant", [], ["shape_DHW_4"], value_ints=[-1, 4]),
        h.make_node("CastLike", ["minus_one", "theta"], ["minus_one_f"]),
        h.make_node("CastLike", ["zero", "theta"], ["zero_f"]),
        h.make_node("CastLike", ["one", "theta"], ["one_f"]),
        h.make_node("CastLike", ["two", "theta"], ["two_f"]),
        h.make_node("Constant", [], ["ac_val"], value_int=align_corners),
        h.make_node("Equal", ["ac_val", "zero"], ["ac_eq_zero"]),
        h.make_node("Size", ["size"], ["size_ndim"]),
        h.make_node("Equal", ["size_ndim", "four"], ["is_2d"]),
        h.make_node("If", ["is_2d"], ["N", "C", "D", "H", "W"], then_branch=dim_split_then, else_branch=dim_split_else),
        h.make_node("Concat", ["N", "C", "D", "H", "W"], ["size_NCDHW"], axis=0),
        h.make_node("If", ["is_2d"], ["theta_3d"], then_branch=theta_then, else_branch=theta_else),
        h.make_node("Slice", ["size_NCDHW", "two_1d", "five_1d"], ["dhw_sh"]),
        h.make_node("ConstantOfShape", ["dhw_sh"], ["z_dhw_raw"]),
        h.make_node("CastLike", ["z_dhw_raw", "theta"], ["z_dhw"]),
        h.make_node("Add", ["z_dhw", "one_f"], ["ones_dhw"]),
        h.make_node("CastLike", ["D", "zero_f"], ["D_f"]),
        h.make_node("CastLike", ["H", "zero_f"], ["H_f"]),
        h.make_node("CastLike", ["W", "zero_f"], ["W_f"]),
        h.make_node("If", ["ac_eq_zero"], ["st_d", "step_d", "st_h", "step_h", "st_w", "step_w"], then_branch=ac_then, else_branch=ac_else),
        h.make_node("Range", ["zero", "W", "one"], ["w_int"]),
        h.make_node("CastLike", ["w_int", "step_w"], ["w_flt"]),
        h.make_node("Mul", ["w_flt", "step_w"], ["w_step"]),
        h.make_node("Add", ["st_w", "w_step"], ["gw0"]),
        h.make_node("Range", ["zero", "H", "one"], ["h_int"]),
        h.make_node("CastLike", ["h_int", "step_h"], ["h_flt"]),
        h.make_node("Mul", ["h_flt", "step_h"], ["h_step"]),
        h.make_node("Add", ["st_h", "h_step"], ["gh0"]),
        h.make_node("Range", ["zero", "D", "one"], ["d_int"]),
        h.make_node("CastLike", ["d_int", "step_d"], ["d_flt"]),
        h.make_node("Mul", ["d_flt", "step_d"], ["d_step"]),
        h.make_node("Add", ["st_d", "d_step"], ["gd0"]),
        h.make_node("Transpose", ["z_dhw"], ["z_hwd"], perm=[1, 2, 0]),
        h.make_node("Add", ["z_hwd", "gd0"], ["gd1"]),
        h.make_node("Transpose", ["gd1"], ["gd"], perm=[2, 0, 1]),
        h.make_node("Transpose", ["z_dhw"], ["z_dwh"], perm=[0, 2, 1]),
        h.make_node("Add", ["z_dwh", "gh0"], ["gh1"]),
        h.make_node("Transpose", ["gh1"], ["gh"], perm=[0, 2, 1]),
        h.make_node("Add", ["gw0", "z_dhw"], ["gw"]),
        h.make_node("Unsqueeze", ["gw", "minus_one"], ["gw_u"]),
        h.make_node("Unsqueeze", ["gh", "minus_one"], ["gh_u"]),
        h.make_node("Unsqueeze", ["gd", "minus_one"], ["gd_u"]),
        h.make_node("Unsqueeze", ["ones_dhw", "minus_one"], ["ones_u"]),
        h.make_node("Concat", ["gw_u", "gh_u", "gd_u", "ones_u"], ["orig_grid"], axis=-1),
        h.make_node("Reshape", ["orig_grid", "shape_DHW_4"], ["orig_DHW_4"]),
        h.make_node("Transpose", ["orig_DHW_4"], ["orig_4_DHW_"]),
        h.make_node("CastLike", ["orig_4_DHW_", "theta_3d"], ["orig_4_DHW"]),
        h.make_node("MatMul", ["theta_3d", "orig_4_DHW"], ["grid_N3_DHW"]),
        h.make_node("Transpose", ["grid_N3_DHW"], ["grid_N_DHW_3"], perm=[0, 2, 1]),
        h.make_node("Concat", ["N", "D", "H", "W", "three_1d"], ["N_D_H_W_3"], axis=-1),
        h.make_node("Reshape", ["grid_N_DHW_3", "N_D_H_W_3"], ["grid_3d_raw"]),
        h.make_node("CastLike", ["grid_3d_raw", "theta_3d"], ["grid_3d"]),
        h.make_node("If", ["is_2d"], ["grid"], then_branch=out_then, else_branch=out_else),
    ]
    return model(nodes, [tensor("theta", theta_shape), tensor("size", [size_len], T.INT64)], [tensor("grid", grid_shape)], version=18)


def cases():
    x_scan = np.array([0.5, -0.25], np.float32)
    seq_scan = np.array([[0.5, 1.0], [-0.25, 0.5], [1.0, -0.5]], np.float32)
    yield "scan-carry", scan_carry_graph(), dict(x=x_scan, seq=seq_scan)

    x_crop = (np.arange(8 * 6 * 2, dtype=np.float32).reshape(8, 6, 2) - 40) * 0.25
    yield "crop-pad", center_crop_pad_graph([8, 6, 2], [4, 7, 2]), dict(x=x_crop, shape=ints(4, 7, 2))

    x_axes = (np.arange(2 * 8 * 6, dtype=np.float32).reshape(2, 8, 6) - 30) * 0.25
    yield "crop-pad-axes", center_crop_pad_graph([2, 8, 6], [2, 4, 7], axes=[-2, -1]), dict(x=x_axes, shape=ints(4, 7))

    theta2 = (np.arange(2 * 2 * 3, dtype=np.float32).reshape(2, 2, 3) - 5) * 0.25
    yield "guarded-if-2d", affine_grid_graph([2, 2, 3], 4, [2, 3, 5, 2], align_corners=1), dict(theta=theta2, size=ints(2, 3, 3, 5))

    theta3 = (np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4) - 10) * 0.25
    yield "guarded-if-3d", affine_grid_graph([2, 3, 4], 5, [2, 3, 5, 5, 3], align_corners=1), dict(theta=theta3, size=ints(2, 3, 3, 5, 5))


def changes(name, graph, feeds):
    if name == "scan-carry":
        yield "neg", dict(x=-feeds["x"], seq=-feeds["seq"]), 0
        return
    if name == "crop-pad":
        x = -feeds["x"]
        for sh, code in (([4, 7, 2], 0), ([4, 6, 2], 2), ([4, 9, 2], 2), ([0, 7, 2], 2), ([-4, 7, 2], 2)):
            yield str(sh), dict(x=x, shape=ints(*sh)), code
        return
    if name == "crop-pad-axes":
        x = -feeds["x"]
        for sh, code in (([4, 7], 0), ([4, 5], 2), ([9, 7], 2), ([-2, 7], 2)):
            yield str(sh), dict(x=x, shape=ints(*sh)), code
        return
    if name == "guarded-if-2d":
        theta = feeds["theta"]
        for sz, code in (
            ([2, 99, 3, 5], 0),
            ([2, 3, 3, 6], 2),
            ([2, 3, 0, 5], 2),
            ([2, 3, -1, 5], 2),
            ([1, 3, 3, 5], 2),
            ([3, 3, 3, 5], 2),
        ):
            yield str(sz), dict(theta=theta, size=ints(*sz)), code
        return
    if name == "guarded-if-3d":
        theta = feeds["theta"]
        for sz, code in (
            ([2, 77, 3, 5, 5], 0),
            ([-1, 3, 3, 5, 5], 0),
            ([2, 3, 1, 5, 5], 2),
            ([2, 3, 3, 5, 6], 2),
            ([3, 3, 3, 5, 5], 2),
        ):
            yield str(sz), dict(theta=theta, size=ints(*sz)), code


def codes(name):
    if name in ("crop-pad-axes", "guarded-if-2d"):
        return {"success": 0, "index_out_of_range": 1, "invalid_shape": 2}
    return {"success": 0, "invalid_shape": 2}


if __name__ == "__main__":
    run(cases(), {"scan-carry", "crop-pad", "crop-pad-axes", "guarded-if-2d", "guarded-if-3d"}, changes, codes=codes)
