"""Attention keeps f32 queries and f32 softmax probabilities (contract: f32 q, f32 softmax).

Every native attention lowering takes queries and probabilities that carry more bits than f16. A lowering that rounds
either to f16 for the matrix unit changes the scores by about 2^-12 of |q||k| and moves a greedy token
Each case compares the device with an f64 evaluation of the source operator.
"""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from tspc import ops

# Device f32 attention: the queries and probabilities enter the matrix unit as two f16 parts (about 22 bits), the
# products are exact and the sums are f32: at most 7.4e-7 here. Rounding either to f16 errs by 1.2e-4 to 3.3e-3.
BOUND = 4e-6
H, HKV, D = 4, 2, 4


def reference_paged(q, kp, vp, tables, lens, page, extra=None):
    q, kp, vp = (np.asarray(x, np.float64) for x in (q, kp, vp))
    R, G = q.shape[0], H // HKV
    out = np.zeros((R, H, D))
    for r in range(R):
        slots = [int(tables[r, c // page]) * page + c % page for c in range(int(lens[r]))]
        for h in range(H):
            k, v = kp[slots, h // G], vp[slots, h // G]
            s = k @ q[r, h] * D ** -0.5
            if extra is not None:
                s = s + np.asarray(extra[r, slots], np.float64)
            keep = np.isfinite(s)
            p = np.exp(s[keep] - s[keep].max())
            out[r, h] = (p / p.sum()) @ v[keep]
    return out.reshape(R, H * D)


def reference_sink(q, kp, vp, mask, sink):
    q, kp, vp, mask = (np.asarray(x, np.float64) for x in (q, kp, vp, mask))
    R, G = q.shape[0], H // HKV
    out = np.zeros((R, H, D))
    for r in range(R):
        live = np.isfinite(mask[r])
        for h in range(H):
            s = kp[live, h // G] @ q[r, h] * D ** -0.5 + mask[r, live]
            m = max(s.max(), float(sink[h]))
            p = np.exp(s - m)
            out[r, h] = p @ vp[live, h // G] / (p.sum() + np.exp(float(sink[h]) - m))
    return out.reshape(R, H * D)


class AttentionPrecision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        missing = [k for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM') if not os.environ.get(k)]
        if missing:
            raise AssertionError(f'missing required native compiler/ISS environment variables: {missing}')

    def run_device(self, model, values, specs, profile, part, window, inputs, rows, visible):
        from tspc import fx, machine, runtime, step_args
        self.addCleanup(machine.use, 'ref')
        lanes = machine.use(profile).vlanes
        source = fx.module(model, specs, list(values.values()))
        source = source.replace('opentsp.role = "state"', 'opentsp.role = "state", opentsp.state_kind = "kv_pool"')
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            flags = [f'--tspc-partition={part} stages=1 head-chips=0 machine={profile}'] if part else []
            lower = subprocess.run([os.environ['TSPC_OPT'], f'--tspc-machine={profile}', *flags,
                                    f'--tspc-lower-general=machine={profile} window={window}', '--mlir-print-op-generic'],
                                   input=source, text=True, capture_output=True)
            self.assertEqual(lower.returncode, 0, lower.stderr[-6000:])
            text = lower.stdout
            path, manifest = root / 'program.mlir', root / 'program.json'
            path.write_text(text)
            sched = subprocess.run([os.environ['TSPC_SCHED'], str(path), '--system', f'--machine={profile}',
                                    '--ots-asm', os.environ['OTS_ASM'], '--manifest', str(manifest),
                                    '-o', str(root / 'program')], text=True, capture_output=True)
            self.assertEqual(sched.returncode, 0, sched.stderr[-6000:])
            residents = step_args.residents(specs, inputs, lanes, l1_text=text)
            rt = runtime.Runtime(json.loads(manifest.read_text()), residents, os.environ['OTS_ASM'])
            try:
                args = step_args.l1_args(step_args.arg_listing(text), inputs, lanes, visible)
                outputs, _ = rt.step(args, list(range(rows)))
                return step_args.logits_of(outputs, rows, H * D, lanes)
            finally:
                close = getattr(rt.sys, 'close', None)
                if close:
                    close()

    @staticmethod
    def operands(rows, slots, seed):
        rng = np.random.default_rng(seed)
        # f32 queries with full significands; scores of a few units
        q = (rng.normal(size=(rows, H, D)) * 3).astype(np.float32)
        k = (rng.normal(size=(slots, HKV, D)) * 3).astype(np.float16)
        v = rng.uniform(-1, 1, size=(slots, HKV, D)).astype(np.float16)
        return q, k, v

    def check(self, actual, expected):
        error = np.abs(actual[:len(expected)].astype(np.float64) - expected)
        self.assertLessEqual(float(error.max()), BOUND, f'max |device - f64| {float(error.max()):.3g}')

    def test_paged(self):
        for profile in ('mini', 'ref'):
            page = 4 if profile == 'mini' else 16
            cases = [('', 0, 1), ('tp=1 cp=1', 0, 1), ('tp=2 cp=1', 0, 1), ('tp=2 cp=2', 0, 2)]
            if profile == 'mini':
                cases.append(('', 1, 1))
            for part, window, pages in cases:
                for masked in (False, True):
                    with self.subTest(profile=profile, part=part, window=window, masked=masked):
                        S = page * pages
                        class Step(torch.nn.Module):
                            def forward(self, q, kp, vp, tables, lens, extra):
                                ctx = (ops.paged_attention_masked(q, kp, vp, tables, lens, extra, page) if masked else
                                       ops.paged_attention(q, kp, vp, tables, lens, page))
                                return ctx.reshape(1, H * D)
                        q, k, v = self.operands(1, S, 11 + pages)
                        n = min(S, 3 if pages == 1 else page + 2)
                        extra = np.zeros((1, S), np.float32)
                        if masked:
                            extra[0, 1] = -np.inf
                            extra[0, 0] = 0.75
                        values = dict(q=torch.from_numpy(q), kp=torch.from_numpy(k), vp=torch.from_numpy(v),
                                      tables=torch.arange(pages, dtype=torch.int32)[None],
                                      lens=torch.tensor([n], dtype=torch.int32), extra=torch.from_numpy(extra))
                        specs = [(name, list(t.shape), 'i32' if t.dtype == torch.int32 else
                                  'f16' if t.dtype == torch.float16 else 'f32',
                                  'state' if name in ('kp', 'vp') else 'runtime') for name, t in values.items()]
                        inputs = {name: t.numpy().copy() for name, t in values.items()}
                        actual = self.run_device(Step(), values, specs, profile, part, window, inputs, 1,
                                                 lambda r: list(range(n)))
                        self.check(actual, reference_paged(q, k, v, inputs['tables'], inputs['lens'], page,
                                                           extra if masked else None))

    def test_sink_single_and_dual(self):
        for profile in ('mini', 'ref'):
            for part, S in (('', 8), ('tp=2 cp=1', 8), ('tp=2 cp=2', 16)):
                for dual in (False, True):
                    with self.subTest(profile=profile, part=part, dual=dual):
                        class Step(torch.nn.Module):
                            def forward(self, q, kp, vp, mask, mask2, sink):
                                ctx = (ops.dual_attn_pool_sink(q, kp, mask, vp, mask2, sink) if dual else
                                       ops.attn_pool_sink(q, kp, vp, mask, sink))
                                return ctx.reshape(1, H * D)
                        q, k, v = self.operands(1, S, 29 + S)
                        mask = np.full((1, S), -np.inf, np.float32)
                        mask[0, :5] = [0, 0.5, -0.25, 0, 1]
                        mask2 = np.full((1, S), -np.inf, np.float32)
                        mask2[0, [1, 3]] = [0, -0.5]
                        sink = np.array([0.5, -1, 0.25, 2], np.float32)
                        values = dict(q=torch.from_numpy(q), kp=torch.from_numpy(k), vp=torch.from_numpy(v),
                                      mask=torch.from_numpy(mask), mask2=torch.from_numpy(mask2),
                                      sink=torch.from_numpy(sink))
                        specs = [(name, list(t.shape), 'f16' if t.dtype == torch.float16 else 'f32',
                                  'state' if name in ('kp', 'vp') else 'weight' if name == 'sink' else 'runtime')
                                 for name, t in values.items()]
                        inputs = {name: t.numpy().copy() for name, t in values.items()}
                        actual = self.run_device(Step(), values, specs, profile, part, 0, inputs, 1, lambda r: [])
                        if dual:
                            pool = np.concatenate([k, v])
                            expected = reference_sink(q, pool, pool, np.concatenate([mask, mask2], -1), sink)
                        else:
                            expected = reference_sink(q, k, v, mask, sink)
                        self.check(actual, expected)

    def test_query_beyond_f16(self):
        # f32 query elements beyond the f16 range (|q| >= 65520 rounds to f16 inf): the parts are scaled into the f16
        # range per query vector (avoid NaN overflow)
        for profile in ('mini', 'ref'):
            page = 4 if profile == 'mini' else 16
            for part, pages in (('', 1), ('tp=2 cp=2', 2)):
                with self.subTest(profile=profile, part=part):
                    S = page * pages
                    class Step(torch.nn.Module):
                        def forward(self, q, kp, vp, tables, lens):
                            return ops.paged_attention(q, kp, vp, tables, lens, page).reshape(1, H * D)
                    q, k, v = self.operands(1, S, 61 + pages)
                    q[0, 0, 0], q[0, 1, 1], q[0, 2, 3] = 7e4, -1e5, 1e30
                    q[0, 3] *= np.float32(2.0 ** -30)
                    n = min(S, 3 if pages == 1 else page + 2)
                    values = dict(q=torch.from_numpy(q), kp=torch.from_numpy(k), vp=torch.from_numpy(v),
                                  tables=torch.arange(pages, dtype=torch.int32)[None],
                                  lens=torch.tensor([n], dtype=torch.int32))
                    specs = [(name, list(t.shape), 'i32' if t.dtype == torch.int32 else
                              'f16' if t.dtype == torch.float16 else 'f32',
                              'state' if name in ('kp', 'vp') else 'runtime') for name, t in values.items()]
                    inputs = {name: t.numpy().copy() for name, t in values.items()}
                    actual = self.run_device(Step(), values, specs, profile, part, 0, inputs, 1,
                                             lambda r: list(range(n)))
                    expected = reference_paged(q, k, v, inputs['tables'], inputs['lens'], page)
                    self.assertTrue(np.isfinite(expected).all())
                    self.check(actual, expected)
            with self.subTest(profile=profile, part='sink'):
                class Sink(torch.nn.Module):
                    def forward(self, q, kp, vp, mask, sink):
                        return ops.attn_pool_sink(q, kp, vp, mask, sink).reshape(1, H * D)
                q, k, v = self.operands(1, 8, 67)
                q[0, 0, 0], q[0, 1, 1] = 7e4, -1e5
                mask = np.zeros((1, 8), np.float32)
                sink = np.array([0.5, -1, 0.25, 2], np.float32)
                values = dict(q=torch.from_numpy(q), kp=torch.from_numpy(k), vp=torch.from_numpy(v),
                              mask=torch.from_numpy(mask), sink=torch.from_numpy(sink))
                specs = [(name, list(t.shape), 'f16' if t.dtype == torch.float16 else 'f32',
                          'state' if name in ('kp', 'vp') else 'weight' if name == 'sink' else 'runtime')
                         for name, t in values.items()]
                inputs = {name: t.numpy().copy() for name, t in values.items()}
                actual = self.run_device(Sink(), values, specs, profile, '', 0, inputs, 1, lambda r: [])
                self.check(actual, reference_sink(q, k, v, mask, sink))

    def test_mixed_magnitude_query_isolated_signal(self):
        """Large query lane with zero key coefficient must not erase a smaller decisive coordinate."""
        cases = [
            ('g0', [0.0, 1.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0], 1.0 / (1.0 + np.exp(-2.0))),
            ('g65536', [65536.0, 1.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0], 1.0 / (1.0 + np.exp(-2.0))),
            ('g2p60', [float(2 ** 60), 1.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0], 1.0 / (1.0 + np.exp(-2.0))),
            ('neg_g2p60', [-float(2 ** 60), 1.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0], 1.0 / (1.0 + np.exp(-2.0))),
            ('g2p120', [float(2 ** 120), 1.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0], 1.0 / (1.0 + np.exp(-2.0))),
            ('residual_lane', [float(2 ** 60 + 2 ** 40), 1.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0], 1.0 / (1.0 + np.exp(-2.0))),
            ('four_scales', [float(2 ** 60), float(2 ** 30), 1.0, float(2 ** -14)], [0.0, 0.0, 0.0, float(2 ** 15)],
             1.0 / (1.0 + np.exp(-1.0))),
            ('max_and_subnormal', [float(2 ** 127), float(2 ** -149), 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], 0.5),
        ]
        for profile in ('mini', 'ref'):
            page = 4 if profile == 'mini' else 16
            for part, pages in (('', 1), ('tp=2 cp=2', 2)):
                S = page * pages
                class Step(torch.nn.Module):
                    def forward(self, q, kp, vp, tables, lens):
                        return ops.paged_attention(q, kp, vp, tables, lens, page).reshape(1, H * D)
                for tag, q_vec, k1_vec, analytical in cases:
                    with self.subTest(profile=profile, part=part, case=tag):
                        q = np.zeros((1, H, D), dtype=np.float32)
                        q[0, :, :] = np.array(q_vec, dtype=np.float32)
                        k = np.zeros((S, HKV, D), dtype=np.float16)
                        v = np.zeros_like(k)
                        k[1, :, :] = np.array(k1_vec, dtype=np.float16)
                        v[1, :, :] = 1.0
                        values = dict(q=torch.from_numpy(q), kp=torch.from_numpy(k), vp=torch.from_numpy(v),
                                      tables=torch.arange(pages, dtype=torch.int32)[None],
                                      lens=torch.tensor([2], dtype=torch.int32))
                        specs = [(name, list(t.shape), 'i32' if t.dtype == torch.int32 else
                                  'f16' if t.dtype == torch.float16 else 'f32',
                                  'state' if name in ('kp', 'vp') else 'runtime') for name, t in values.items()]
                        inputs = {name: t.numpy().copy() for name, t in values.items()}
                        actual = self.run_device(Step(), values, specs, profile, part, 0, inputs, 1, lambda r: [0, 1])
                        expected = reference_paged(q, k, v, inputs['tables'], inputs['lens'], page)
                        self.assertTrue(np.isfinite(actual[:1]).all())
                        self.assertLessEqual(float(np.max(np.abs(actual[:1].astype(np.float64) - analytical))), BOUND)
                        self.check(actual, expected)
            with self.subTest(profile=profile, part='sink_mixed'):
                class Sink(torch.nn.Module):
                    def forward(self, q, kp, vp, mask, sink):
                        return ops.attn_pool_sink(q, kp, vp, mask, sink).reshape(1, H * D)
                q = np.zeros((1, H, D), dtype=np.float32)
                q[0, :, 0] = float(2 ** 60)
                q[0, :, 1] = 1.0
                k = np.zeros((8, HKV, D), dtype=np.float16)
                v = np.zeros_like(k)
                k[1, :, 1] = 4.0
                v[1, :, :] = 1.0
                mask = np.full((1, 8), -np.inf, dtype=np.float32)
                mask[0, :2] = 0.0
                sink = np.zeros((H,), dtype=np.float32)
                values = dict(q=torch.from_numpy(q), kp=torch.from_numpy(k), vp=torch.from_numpy(v),
                              mask=torch.from_numpy(mask), sink=torch.from_numpy(sink))
                specs = [(name, list(t.shape), 'f16' if t.dtype == torch.float16 else 'f32',
                          'state' if name in ('kp', 'vp') else 'weight' if name == 'sink' else 'runtime')
                         for name, t in values.items()]
                inputs = {name: t.numpy().copy() for name, t in values.items()}
                actual = self.run_device(Sink(), values, specs, profile, '', 0, inputs, 1, lambda r: [])
                analytical = np.exp(2.0) / (2.0 + np.exp(2.0))
                self.assertTrue(np.isfinite(actual[:1]).all())
                self.assertLessEqual(float(np.max(np.abs(actual[:1].astype(np.float64) - analytical))), BOUND)
                self.check(actual, reference_sink(q, k, v, mask, sink))

    def test_large_s_exact_24bit_and_sibling_nonfinite(self):
        """Large-S invariant: exact 24-bit cancellation and sibling-head NaN/inf isolation across S>=32/sink/CP."""
        q_24 = [8392705.0, 8392704.0, 0.0, 0.0]
        k1_24 = [1.0, -1.0, 0.0, 0.0]
        sig_half = 1.0 / (1.0 + np.exp(-0.5))
        configs = [
            ('ref_S64_24bit', 'ref', '', 64, q_24, k1_24, None, False, False, sig_half),
            ('ref_S32_24bit', 'ref', '', 32, q_24, k1_24, None, False, False, sig_half),
            ('ref_S64_sib_nan', 'ref', '', 64, q_24, k1_24, float('nan'), False, False, sig_half),
            ('ref_S64_sib_inf', 'ref', '', 64, q_24, k1_24, float('inf'), False, False, sig_half),
            ('ref_S64_masked_24bit', 'ref', '', 64, q_24, k1_24, None, True, False, sig_half),
            ('ref_S64_sink_24bit', 'ref', '', 64, q_24, k1_24, None, False, True, np.exp(0.5) / (2.0 + np.exp(0.5))),
            ('ref_S64_g2p60', 'ref', '', 64, [float(2 ** 60), 1.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0],
             None, False, False, 1.0 / (1.0 + np.exp(-2.0))),
            ('ref_tp2cp2_S128_24bit', 'ref', 'tp=2 cp=2', 128, q_24, k1_24, None, False, False, sig_half),
            ('mini_S16_24bit', 'mini', '', 16, q_24, k1_24, None, False, False, sig_half),
            ('mini_S16_sib_nan', 'mini', '', 16, q_24, k1_24, float('nan'), False, False, sig_half),
        ]
        for tag, profile, part, S, q_vec, k1_vec, sib_nf, masked, sink, analytical in configs:
            with self.subTest(case=tag):
                pages = 2 if part else 1
                page = S // pages
                q = np.zeros((1, H, D), dtype=np.float32)
                q[0, :, :] = np.array(q_vec, dtype=np.float32)
                k = np.zeros((S, HKV, D), dtype=np.float16)
                v = np.zeros_like(k)
                k[1, 0, :] = np.array(k1_vec, dtype=np.float16)
                k[1, 1, :] = np.array(k1_vec, dtype=np.float16)
                if sib_nf is not None:
                    k[0, 1, 0] = np.float16(sib_nf)
                    k[1, 1, 0] = np.float16(sib_nf)
                    k[2, 0, 0] = np.float16('nan')
                    k[2, 1, 0] = np.float16('inf')
                v[1, :, :] = 1.0
                k_ref = k.copy()
                if sib_nf is not None:
                    k_ref[:, 1, :] = 0.0
                if sink:
                    mask = np.full((1, S), -np.inf, dtype=np.float32)
                    mask[0, :2] = 0.0
                    sink_arr = np.zeros((H,), dtype=np.float32)
                    class Sink(torch.nn.Module):
                        def forward(self, q, kp, vp, mask, sink):
                            return ops.attn_pool_sink(q, kp, vp, mask, sink).reshape(1, H * D)
                    values = dict(q=torch.from_numpy(q), kp=torch.from_numpy(k), vp=torch.from_numpy(v),
                                  mask=torch.from_numpy(mask), sink=torch.from_numpy(sink_arr))
                    specs = [(name, list(t.shape), 'f16' if t.dtype == torch.float16 else 'f32',
                              'state' if name in ('kp', 'vp') else 'weight' if name == 'sink' else 'runtime')
                             for name, t in values.items()]
                    inputs = {name: t.numpy().copy() for name, t in values.items()}
                    actual = self.run_device(Sink(), values, specs, profile, part, 0, inputs, 1, lambda r: [])
                    expected = reference_sink(q, k_ref, v, mask, sink_arr)
                else:
                    extra = np.zeros((1, S), dtype=np.float32)
                    if masked:
                        extra[0, 2] = -np.inf
                    class Step(torch.nn.Module):
                        def forward(self, q, kp, vp, tables, lens, *ext):
                            ctx = (ops.paged_attention_masked(q, kp, vp, tables, lens, ext[0], page)
                                   if ext else ops.paged_attention(q, kp, vp, tables, lens, page))
                            return ctx.reshape(1, H * D)
                    values = dict(q=torch.from_numpy(q), kp=torch.from_numpy(k), vp=torch.from_numpy(v),
                                  tables=torch.arange(pages, dtype=torch.int32)[None],
                                  lens=torch.tensor([2], dtype=torch.int32))
                    if masked:
                        values['extra'] = torch.from_numpy(extra)
                    specs = [(name, list(t.shape), 'i32' if t.dtype == torch.int32 else
                              'f16' if t.dtype == torch.float16 else 'f32',
                              'state' if name in ('kp', 'vp') else 'runtime') for name, t in values.items()]
                    inputs = {name: t.numpy().copy() for name, t in values.items()}
                    actual = self.run_device(Step(), values, specs, profile, part, 0, inputs, 1, lambda r: [0, 1])
                    expected = reference_paged(q, k_ref, v, inputs['tables'], inputs['lens'], page,
                                               extra if masked else None)
                head_slice = slice(0, 2 * D) if sib_nf is not None else slice(0, H * D)
                got = actual[:1, head_slice].astype(np.float64)
                want = expected[:1, head_slice]
                self.assertTrue(np.isfinite(got).all())
                self.assertLessEqual(float(np.max(np.abs(got - analytical))), BOUND)
                self.assertLessEqual(float(np.max(np.abs(got - want))), BOUND)

    def test_ring_prefill(self):
        for profile in ('mini', 'ref'):
            with self.subTest(profile=profile):
                page = 16
                # ring prefill attends to the rows this step writes (slots 0 and 1), as prefill does
                class Step(torch.nn.Module):
                    def forward(self, q, kp, vp, tables, lens, krow, vrow, slots):
                        kp = ops.kv_write(kp, krow, slots)
                        vp = ops.kv_write(vp, vrow, slots)
                        return ops.paged_attention(q, kp, vp, tables, lens).reshape(2, H * D), kp, vp
                q, k, v = self.operands(2, 2 * page, 47)
                values = dict(q=torch.from_numpy(q), kp=torch.zeros((2 * page, HKV, D), dtype=torch.float16),
                              vp=torch.zeros((2 * page, HKV, D), dtype=torch.float16),
                              tables=torch.tensor([[0, 1], [0, 1]], dtype=torch.int32),
                              lens=torch.tensor([1, 2], dtype=torch.int32),
                              krow=torch.from_numpy(k[:2].astype(np.float32)), vrow=torch.from_numpy(v[:2].astype(np.float32)),
                              slots=torch.tensor([0, 1], dtype=torch.int32))
                specs = [(name, list(t.shape), 'i32' if t.dtype == torch.int32 else
                          'f16' if t.dtype == torch.float16 else 'f32',
                          'state' if name in ('kp', 'vp') else 'runtime') for name, t in values.items()]
                inputs = {name: t.numpy().copy() for name, t in values.items()}
                actual = self.run_device(Step(), values, specs, profile, 'tp=1 cp=2 prefill-cp', 0, inputs, 2,
                                         lambda r: list(range(r + 1)))
                self.check(actual, reference_paged(q, k, v, inputs['tables'], inputs['lens'], page))


if __name__ == '__main__':
    unittest.main()
