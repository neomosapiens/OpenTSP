"""Verify Col2Im, RoiAlign and DeformConv spatial window lowering on the ISS."""
from concurrent.futures import ThreadPoolExecutor
import json
import math

import numpy as np
from onnx import TensorProto as T, helper as h

import compiler_device_execution as d
from compiler_device_state import options
from compiler_onnx_import_check import model, tensor


def col2im_oracle(x, image_shape, block_shape, pads, strides, dilations):
    rank = len(image_shape)
    out = np.zeros((x.shape[0], x.shape[1] // math.prod(block_shape), *image_shape), x.dtype)
    block_out = []
    for axis in range(rank):
        span = (block_shape[axis] - 1) * dilations[axis] + 1
        left = image_shape[axis] + pads[axis] + pads[axis + rank] - span
        block_out.append(0 if left < 0 else left // strides[axis] + 1)
    assert math.prod(block_out) == x.shape[2]
    for n in range(x.shape[0]):
        for cg in range(x.shape[1]):
            c = cg // math.prod(block_shape)
            tap = np.unravel_index(cg % math.prod(block_shape), block_shape)
            for l in range(x.shape[2]):
                bcoord = np.unravel_index(l, block_out)
                dst = [
                    bcoord[axis] * strides[axis] + tap[axis] * dilations[axis] - pads[axis]
                    for axis in range(rank)
                ]
                if all(0 <= dst[axis] < image_shape[axis] for axis in range(rank)):
                    out[(n, c, *dst)] += x[n, cg, l]
    return out


def bilinear_pixel(x, batch, channel, coords, roi, maximum=False):
    rank = len(coords)
    lower = []
    frac = []
    for axis, val in enumerate(coords):
        size = x.shape[axis + 2]
        if size <= 0 or not math.isfinite(val) or val < -1.0 or val > size:
            return 0.0
        pos = min(max(val, 0.0), size - 1.0) if roi else val
        fl = math.floor(pos)
        lower.append(int(fl))
        frac.append(pos - fl)
    acc = -math.inf if maximum else 0.0
    for bits in range(1 << rank):
        pos = []
        weight = 1.0
        inside = True
        for axis in range(rank):
            corner = (bits >> (rank - 1 - axis)) & 1
            at = lower[axis] + corner
            if at < 0 or at >= x.shape[axis + 2]:
                inside = False
                weight = 0.0
                break
            pos.append(at)
            weight *= frac[axis] if corner else (1.0 - frac[axis])
        term = weight * float(x[(batch, channel, *pos)]) if (inside and weight != 0.0) else 0.0
        acc = max(acc, term) if maximum else (acc + term)
    return acc


def roi_align_oracle(x, rois, batches, out_h, out_w, sampling_ratio, spatial_scale, mode, coord_mode):
    n_rois, c = rois.shape[0], x.shape[1]
    half = coord_mode == "half_pixel"
    maximum = mode == "max"
    out = np.zeros((n_rois, c, out_h, out_w), x.dtype)
    for r in range(n_rois):
        b = int(batches[r])
        x0, y0, x1, y1 = [float(v) * spatial_scale - (0.5 if half else 0.0) for v in rois[r]]
        dx, dy = x1 - x0, y1 - y0
        bin_w = (dx if half else max(dx, 1.0)) / out_w
        bin_h = (dy if half else max(dy, 1.0)) / out_h
        nx = sampling_ratio if sampling_ratio > 0 else int(math.ceil(bin_w))
        ny = sampling_ratio if sampling_ratio > 0 else int(math.ceil(bin_h))
        for ch in range(c):
            for oh in range(out_h):
                for ow in range(out_w):
                    acc = -math.inf if (maximum and nx > 0 and ny > 0) else 0.0
                    for j in range(ny):
                        yv = y0 + (oh + (j + 0.5) / ny) * bin_h
                        for k in range(nx):
                            xv = x0 + (ow + (k + 0.5) / nx) * bin_w
                            val = bilinear_pixel(x, b, ch, (yv, xv), roi=True, maximum=maximum)
                            acc = max(acc, val) if maximum else (acc + val)
                    out[r, ch, oh, ow] = acc if (maximum or nx <= 0 or ny <= 0) else acc / (nx * ny)
    return out


def deform_conv_oracle(x, w, offset, bias, mask, strides, dilations, pads, group, offset_group):
    n, c_in = x.shape[:2]
    c_out, c_per_g = w.shape[:2]
    kernel = w.shape[2:]
    out_spatial = offset.shape[2:]
    rank = len(kernel)
    sites = math.prod(out_spatial)
    k_vol = math.prod(kernel)
    out = np.zeros((n, c_out, *out_spatial), np.float32)
    for idx in np.ndindex(*out.shape):
        batch, co, *osp = idx
        site = np.ravel_multi_index(osp, out_spatial)
        val = float(bias[co]) if bias is not None else 0.0
        for c in range(c_per_g):
            ci = (co // (c_out // group)) * c_per_g + c
            og = ci // (c_in // offset_group)
            off_b = batch * offset_group + og
            for j, tap in enumerate(np.ndindex(*kernel)):
                base = off_b * k_vol + j
                coords = []
                for axis in range(rank):
                    anchor = float(osp[axis] * strides[axis] - pads[axis] + tap[axis] * dilations[axis])
                    shift = float(offset.reshape(n * offset_group * k_vol * rank, sites)[base * rank + axis, site])
                    coords.append(anchor + shift)
                scale = (
                    float(mask.reshape(n * offset_group * k_vol, sites)[base, site])
                    if mask is not None
                    else 1.0
                )
                val += float(w[(co, c, *tap)]) * scale * bilinear_pixel(x, batch, ci, coords, roi=False)
        out[idx] = val
    return out.astype(x.dtype)


def population():
    def approx(rtol, atol):
        def check_close(name, actual, expected):
            np.testing.assert_allclose(
                actual.astype(np.float32), expected.astype(np.float32), rtol=rtol, atol=atol, err_msg=name
            )
        return check_close

    # 1. Col2Im live switch across valid factorizations + invalid shape rejections
    c2i_f32 = model(
        [h.make_node("Col2Im", ["x", "img", "blk"], ["y"])],
        [tensor("x", [1, 5, 5]), tensor("img", [2], T.INT64), tensor("blk", [2], T.INT64)],
        [tensor("y", [1, 1, 5, 5])],
    )
    x1 = np.arange(1, 26, dtype=np.float32).reshape(1, 5, 5)
    c2i_f32_samples = []
    for img, blk, code in (((5, 5), (1, 5), 0), ((5, 5), (5, 1), 0), ((4, 5), (1, 5), 2), ((5, 5), (2, 2), 2)):
        ref = np.empty((1, 1, 5, 5), np.float32) if code else col2im_oracle(x1, img, blk, [0, 0, 0, 0], [1, 1], [1, 1])
        c2i_f32_samples.append(
            ({"x": x1, "img": np.array(img, np.int64), "blk": np.array(blk, np.int64)}, {"y": ref}, code)
        )
    yield "col2im-live-switch", c2i_f32, None, {"success": 0, "invalid_shape": 2}, c2i_f32_samples

    # 2. Col2Im i32 with pads/strides/dilations
    c2i_i32 = model(
        [h.make_node("Col2Im", ["x", "img", "blk"], ["y"], pads=[1, 0, 1, 1], strides=[2, 2], dilations=[1, 2])],
        [tensor("x", [2, 8, 6], T.INT32), tensor("img", [2], T.INT64), tensor("blk", [2], T.INT64)],
        [tensor("y", [2, 2, 4, 5], T.INT32)],
    )
    x2 = np.arange(-48, 48, dtype=np.int32).reshape(2, 8, 6)
    c2i_i32_samples = []
    for blk, code in (((2, 2), 0), ((1, 4), 2)):
        ref = np.empty((2, 2, 4, 5), np.int32) if code else col2im_oracle(x2, (4, 5), blk, [1, 0, 1, 1], [2, 2], [1, 2])
        c2i_i32_samples.append(
            ({"x": x2, "img": np.array([4, 5], np.int64), "blk": np.array(blk, np.int64)}, {"y": ref}, code)
        )
    yield "col2im-padded-i32", c2i_i32, None, {"success": 0, "invalid_shape": 2}, c2i_i32_samples

    # 3. RoiAlign multi-batch max with all-negative data + OOB ROI + out-of-range batch_indices
    roi_max = model(
        [
            h.make_node(
                "RoiAlign",
                ["X", "rois", "batch_indices"],
                ["Y"],
                output_height=2,
                output_width=2,
                sampling_ratio=2,
                spatial_scale=1.0,
                mode="max",
                coordinate_transformation_mode="half_pixel",
            )
        ],
        [tensor("X", [2, 2, 4, 4]), tensor("rois", [2, 4]), tensor("batch_indices", [2], T.INT64)],
        [tensor("Y", [2, 2, 2, 2])],
    )
    neg_x = -np.arange(1, 65, dtype=np.float32).reshape(2, 2, 4, 4) / 10.0
    pos_x = np.arange(1, 65, dtype=np.float32).reshape(2, 2, 4, 4) / 8.0
    r_neg = np.array([[0.5, 0.5, 3.5, 3.5], [-5.0, -5.0, -3.0, -3.0]], np.float32)
    r_pos = np.array([[0.0, 0.0, 4.0, 4.0], [1.0, 1.0, 4.0, 4.0]], np.float32)
    roi_max_samples = []
    for x, r, b, code in (
        (neg_x, r_neg, [1, 0], 0),
        (pos_x, r_pos, [0, 1], 0),
        (pos_x, r_pos, [2, 0], 1),
        (pos_x, r_pos, [-1, 0], 1),
    ):
        b_arr = np.array(b, np.int64)
        ref = (
            np.empty((2, 2, 2, 2), np.float32)
            if code
            else roi_align_oracle(x, r, b_arr, 2, 2, 2, 1.0, "max", "half_pixel")
        )
        roi_max_samples.append(({"X": x, "rois": r, "batch_indices": b_arr}, {"Y": ref}, code))
    yield "roialign-multibatch-max", roi_max, approx(1e-5, 1e-5), {"success": 0, "index_out_of_range": 1}, roi_max_samples

    # 4. RoiAlign adaptive sampling_ratio=0 avg mode + capacity_exceeded + OOB batch
    roi_avg = model(
        [
            h.make_node(
                "RoiAlign",
                ["X", "rois", "batch_indices"],
                ["Y"],
                output_height=2,
                output_width=2,
                sampling_ratio=0,
                spatial_scale=0.5,
                mode="avg",
                coordinate_transformation_mode="output_half_pixel",
            )
        ],
        [tensor("X", [2, 1, 4, 4]), tensor("rois", [2, 4]), tensor("batch_indices", [2], T.INT64)],
        [tensor("Y", [2, 1, 2, 2])],
    )
    ax = np.arange(1, 33, dtype=np.float32).reshape(2, 1, 4, 4) * 0.25
    ar_ok = np.array([[0.0, 0.0, 6.0, 6.0], [2.0, 2.0, 8.0, 8.0]], np.float32)
    ar_big = np.array([[0.0, 0.0, 40.0, 40.0], [0.0, 0.0, 4.0, 4.0]], np.float32)
    roi_avg_samples = []
    for r, b, code in ((ar_ok, [0, 1], 0), (ar_big, [0, 1], 3), (ar_ok, [0, 2], 1)):
        b_arr = np.array(b, np.int64)
        ref = (
            np.empty((2, 1, 2, 2), np.float32)
            if code
            else roi_align_oracle(ax, r, b_arr, 2, 2, 0, 0.5, "avg", "output_half_pixel")
        )
        roi_avg_samples.append(({"X": ax, "rois": r, "batch_indices": b_arr}, {"Y": ref}, code))
    yield (
        "roialign-adaptive-avg",
        roi_avg,
        approx(1e-5, 1e-5),
        {"success": 0, "index_out_of_range": 1, "capacity_exceeded": 3},
        roi_avg_samples,
    )

    # 5. DeformConv grouped + offset_group + bias + mask + border/OOB offsets
    dconv_grp = model(
        [
            h.make_node(
                "DeformConv",
                ["X", "W", "offset", "B", "mask"],
                ["Y"],
                kernel_shape=[2, 2],
                strides=[2, 1],
                dilations=[1, 2],
                pads=[1, 0, 0, 1],
                group=2,
                offset_group=2,
            )
        ],
        [
            tensor("X", [2, 4, 4, 4]),
            tensor("W", [4, 2, 2, 2]),
            tensor("offset", [2, 16, 2, 3]),
            tensor("B", [4]),
            tensor("mask", [2, 8, 2, 3]),
        ],
        [tensor("Y", [2, 4, 2, 3])],
        version=21,
    )
    dx = np.arange(1, 129, dtype=np.float32).reshape(2, 4, 4, 4) * 0.125
    dw = (np.arange(1, 33, dtype=np.float32).reshape(4, 2, 2, 2) - 16.0) * 0.1
    doff0 = np.linspace(-0.5, 1.25, 192, dtype=np.float32).reshape(2, 16, 2, 3)
    doff0[0, 0, 0, 0] = 10.0
    doff1 = -doff0 * 0.5
    dmask0 = np.linspace(0.2, 1.0, 96, dtype=np.float32).reshape(2, 8, 2, 3)
    dmask1 = 1.0 - dmask0
    db0 = np.array([0.5, -1.0, 0.25, 2.0], np.float32)
    db1 = np.array([-0.25, 0.75, 1.5, -0.5], np.float32)
    dconv_grp_samples = []
    for off, b, m in ((doff0, db0, dmask0), (doff1, db1, dmask1)):
        ref = deform_conv_oracle(dx, dw, off, b, m, [2, 1], [1, 2], [1, 0, 0, 1], 2, 2)
        dconv_grp_samples.append(({"X": dx, "W": dw, "offset": off, "B": b, "mask": m}, {"Y": ref}, None))
    yield "deformconv-grouped-f32", dconv_grp, approx(1e-4, 1e-5), None, dconv_grp_samples

    # 6. DeformConv f16 with optional B omitted and mask present
    dconv_f16 = model(
        [h.make_node("DeformConv", ["X", "W", "offset", "", "mask"], ["Y"], kernel_shape=[2, 2])],
        [
            tensor("X", [1, 1, 3, 3], T.FLOAT16),
            tensor("W", [1, 1, 2, 2], T.FLOAT16),
            tensor("offset", [1, 8, 2, 2], T.FLOAT16),
            tensor("mask", [1, 4, 2, 2], T.FLOAT16),
        ],
        [tensor("Y", [1, 1, 2, 2], T.FLOAT16)],
        version=21,
    )
    hx = np.arange(1, 10, dtype=np.float16).reshape(1, 1, 3, 3) * np.float16(0.25)
    hw = np.array([[[[0.5, -0.25], [1.0, 0.5]]]], np.float16)
    hoff0 = np.linspace(-0.5, 0.75, 32, dtype=np.float16).reshape(1, 8, 2, 2)
    hoff1 = -hoff0
    hm0 = np.full((1, 4, 2, 2), np.float16(0.75))
    hm1 = np.linspace(0.25, 1.0, 16, dtype=np.float16).reshape(1, 4, 2, 2)
    dconv_f16_samples = []
    for off, m in ((hoff0, hm0), (hoff1, hm1)):
        ref = deform_conv_oracle(hx, hw, off, None, m, [1, 1], [1, 1], [0, 0, 0, 0], 1, 1)
        dconv_f16_samples.append(({"X": hx, "W": hw, "offset": off, "mask": m}, {"Y": ref}, None))
    yield "deformconv-f16-nobias", dconv_f16, approx(1e-2, 1e-3), None, dconv_f16_samples


def check(item):
    name, graph, comp, codes, samples = item
    blob = graph.SerializeToString(deterministic=True)
    rows = []
    for profile in d.PROFILES:
        for mode in ("mandatory", "selected"):
            row = dict(
                id=f"{name}/{profile}/{mode}",
                source=d.digest(blob),
                calls=[
                    dict(
                        required=code or 0,
                        feeds=[d.digest(v.tobytes()) for v in data.values()],
                        expected=[] if code else [d.digest(v.tobytes()) for v in ref.values()],
                    )
                    for data, ref, code in samples
                ],
            )
            try:
                elf, manifest, info = d.compile_program(args, profile, mode, blob)
                row.update(info)
                for (data, ref, code), entry in zip(samples, row["calls"], strict=True):
                    def record_compare(slot, actual, expected, entry=entry):
                        comp(slot, actual, expected)
                        entry.update(
                            max_abs=float(np.max(np.abs(actual.astype(np.float32) - expected.astype(np.float32)))),
                            reference=expected.tobytes().hex(),
                            execution=actual.tobytes().hex(),
                            dtype=actual.dtype.str,
                        )

                    result = d.execute(
                        profile,
                        elf,
                        manifest,
                        data,
                        ref,
                        code,
                        codes,
                        comparator=record_compare if comp is not None else None,
                    )
                    entry.update(
                        cycles=result["cycles"],
                        observed=result.get("observed", []),
                        shapes=result.get("dimensions"),
                        status=result["status"],
                    )
            except (AssertionError, RuntimeError, KeyError, ValueError) as exc:
                row["failure"] = str(exc)[:700]
            rows.append(row)
    return rows


if __name__ == "__main__":
    args = options()
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = [row for result in pool.map(check, list(population())) for row in result]
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    assert len({r["id"] for r in rows}) == len(rows) == 6 * d.VARIANTS_PER_CASE, len(rows)
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
    assert all(c["cycles"] > 0 for r in rows for c in r["calls"])
    assert all(c["expected"] == c["observed"] for r in rows if r["id"].startswith("col2im-") for c in r["calls"])
