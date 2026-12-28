"""Process death bypasses clean close and SQLite finalizers."""

import multiprocessing
import os
import sqlite3
import tempfile
import unittest
from dataclasses import replace

import numpy as np
from onnx import TensorProto as T, helper as h
from test_pipeline import AdmissionError, Config, chain, compile_onnx, load
from tspc.contracts import canonical, decode, digest
from tspc.faults import DeviceFault
from tspc.session import Cursor, Session


def values(n):
    return np.full((2, 3), n, np.float32)


def crash(deployment, path, where):
    with Session(deployment, path) as s:
        original = s._save

        def cut(doc):
            if where == "launch" and doc["intent"] is None:
                os._exit(87)
            original(doc)
            if where == "intent" or doc["intent"] is None:
                os._exit(86)

        s._save = cut
        s.step(s.cursor, {"delta": values(3)})


class State(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.getenv("TSPC_OPT"):
            raise AssertionError("missing required native OpenTSP tool environment variable: TSPC_OPT")

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.journal = d.name + "/state"
        c = Config(policy="host-checkpoint", state=(("x0", "x2"),))
        self.a = compile_onnx(chain(2), config=c, work_dir=d.name)
        self.b = compile_onnx(
            chain(2), config=replace(c, profile="ref", ranks=2, search_limit=1), work_dir=d.name
        )
        self.init = {"x0": values(5)}

    def test_state(self):
        with self.assertRaises(AdmissionError):
            load(self.a)
        with Session(self.a, self.journal, initial=self.init) as s:
            with self.assertRaises(AdmissionError):
                Session(self.a, self.journal)
            first = s.cursor
            with self.assertRaises(ValueError):
                s.step(first, {"x0": values(0), "delta": values(3)})
            second, out = s.step(first, {"delta": values(3)})
            np.testing.assert_array_equal(out["x2"], values(11))
            out["x2"][:] = 0
            np.testing.assert_array_equal(s.step(first, {"delta": values(3)})[1]["x2"], values(11))
            with self.assertRaises(AdmissionError):
                s.step(first, {"delta": values(4)})
            new = s.migrate(second, self.b)
            with self.assertRaises(AdmissionError):
                s.step(second, {"delta": values(1)})
            third, out = s.step(new, {"delta": values(-2)})
            np.testing.assert_array_equal(out["x2"], values(7))
        with self.assertRaises(AdmissionError):
            Session(self.a, self.journal)
        with Session(self.b, self.journal) as s:
            self.assertGreater(s.cursor.term, third.term)
            with self.assertRaises(AdmissionError):
                s.step(third, {"delta": values(0)})
            _, out = s.step(s.cursor, {"delta": values(5)})
            np.testing.assert_array_equal(out["x2"], values(17))

    def test_resident(self):
        from test_pipeline import N, model, v

        n = 37
        graph = model(
            [N("Add", ["x", "delta"], ["next"]), N("Mul", ["next", "delta"], ["z"])],
            [v("x", (n,)), v("delta", (n,))],
            [v("z", (n,)), v("next", (n,))],
        )
        cfg = Config(state=(("x", "next"),))
        d = compile_onnx(graph, work_dir=os.path.dirname(self.journal), config=cfg)
        initial = np.arange(n, dtype="f")
        with Session(d, self.journal, initial={"x": initial}) as s:
            cursor = s.cursor
            ref = initial
            for k in (2, -3, 4):
                cursor, outputs = s.step(cursor, {"delta": np.full(n, k, "f")})
                ref = ref + k
                self.assertEqual(list(outputs), ["z"])
                np.testing.assert_array_equal(outputs["z"], ref * k)
                self.assertEqual(s._doc["state"], {})
        with Session(d, self.journal) as s:
            self.assertTrue(s.uncertain)
            cursor = s.reset(s.cursor, {"x": initial})
            _, outputs = s.step(cursor, {"delta": np.ones(n, "f")})
            np.testing.assert_array_equal(outputs["z"], initial + 1)

    def test_fail_stop(self):
        for cut in ("intent", "launch", "commit"):
            path = self.journal + cut
            with self.subTest(cut=cut):
                with Session(self.b, path, initial=self.init) as s:
                    before = s.cursor
                proc = multiprocessing.get_context("spawn").Process(
                    target=crash, args=(self.b, path, cut)
                )
                proc.start()
                proc.join(30)
                self.assertEqual(proc.exitcode, 87 if cut == "launch" else 86)
                with Session(self.b, path) as s:
                    self.assertEqual(s.uncertain, cut != "commit")
                    self.assertEqual(s.cursor.term, before.term + 2)
                    if s.uncertain:
                        with self.assertRaises(AdmissionError):
                            s.step(s.cursor, {"delta": values(3)})
                        cur = s.reset(s.cursor, self.init)
                    else:
                        cur = replace(s.cursor, ordinal=0)
                    after, out = s.step(cur, {"delta": values(3)})
                    self.assertEqual(after.ordinal, 1)
                    np.testing.assert_array_equal(out["x2"], values(11))

    def test_journal_keeps_a_window_of_results(self):
        def rows():
            with sqlite3.connect(self.journal) as db:
                sizes = dict(db.execute("SELECT ordinal, length(payload) FROM result"))
                return sizes, db.execute("SELECT length(payload) FROM checkpoint").fetchone()[0]

        with Session(self.a, self.journal, initial=self.init, retain=3) as s:
            cursors, outs, written = [s.cursor], [], []
            for i in range(8):
                cursor, out = s.step(cursors[-1], {"delta": values(i)})
                cursors.append(cursor)
                outs.append(out["x2"])
                written.append(rows()[1])
            self.assertEqual(sorted(rows()[0]), [5, 6, 7])
            self.assertLess(max(written) - min(written), 16)  # the checkpoint does not hold earlier steps
            for i in (5, 6, 7):
                np.testing.assert_array_equal(s.step(cursors[i], {"delta": values(i)})[1]["x2"], outs[i])
                with self.assertRaisesRegex(AdmissionError, "conflicting retry"):
                    s.step(cursors[i], {"delta": values(i + 1)})
            with self.assertRaisesRegex(AdmissionError, "evicted"):
                s.step(cursors[4], {"delta": values(4)})
            self.assertEqual(s.issued, 8)
        with Session(self.a, self.journal, retain=None) as s:
            now = s.cursor
            old = Cursor(now.stream, now.term, now.incarnation, 5)
            np.testing.assert_array_equal(s.step(old, {"delta": values(5)})[1]["x2"], outs[5])
            s.step(now, {"delta": values(1)})
            self.assertEqual(sorted(rows()[0]), [5, 6, 7, 8])
            s.reset(s.cursor, self.init)
            self.assertEqual(rows()[0], {})

    def test_journal_of_an_earlier_version(self):
        with Session(self.a, self.journal, initial=self.init) as s:
            _, out = s.step(s.cursor, {"delta": values(3)})
        with sqlite3.connect(self.journal) as db:
            doc = decode(db.execute("SELECT payload FROM checkpoint").fetchone()[0])
            doc["retained"] = {"0": {k: doc[k] for k in ("key", "outputs", "public_sig")}}
            del doc["public_sig"]
            db.execute("UPDATE checkpoint SET payload=?, checksum=?", (canonical(doc), digest(doc)))
            db.execute("DROP TABLE result")
        with Session(self.a, self.journal) as s:
            now = s.cursor
            got = s.step(Cursor(now.stream, now.term, now.incarnation, 0), {"delta": values(3)})[1]
            np.testing.assert_array_equal(got["x2"], out["x2"])
            self.assertEqual(s.step(now, {"delta": values(1)})[0].ordinal, 2)


class RequestFault(unittest.TestCase):
    """An index that is out of range is a fault of one request."""

    @classmethod
    def setUpClass(cls):
        if not os.getenv("TSPC_OPT"):
            raise AssertionError("missing required native OpenTSP tool environment variable: TSPC_OPT")

    def compile(self, folder, **config):
        nodes = [h.make_node("Gather", ["x", "i"], ["y"], axis=0)]
        ports = [h.make_tensor_value_info("x", T.FLOAT, [4, 8]), h.make_tensor_value_info("i", T.INT64, [4])]
        out = [h.make_tensor_value_info("y", T.FLOAT, [4, 8])]
        model = h.make_model(h.make_graph(nodes, "g", ports, out), opset_imports=[h.make_opsetid("", 21)], ir_version=10)
        return compile_onnx(model, config=Config(**config), work_dir=folder)

    def test_deployment_goes_on(self):
        x = np.arange(32, dtype=np.float32).reshape(4, 8)
        for profile in ("mini", "ref"):
            with self.subTest(profile), tempfile.TemporaryDirectory() as folder:
                with load(self.compile(folder, profile=profile)) as program:
                    for index in ([0, 3, 1, -1], [0, 9, 1, 2], [3, 2, 1, 0], [-5, 0, 0, 0], [1, 1, 1, 1]):
                        feed = {"x": x, "i": np.array(index)}
                        if min(index) < -4 or max(index) > 3:
                            with self.assertRaises(DeviceFault) as caught:
                                program.invoke(feed)
                            self.assertEqual((caught.exception.scope, caught.exception.recoverable), ("request", True))
                            self.assertIn("index_out_of_range", str(caught.exception))
                        else:
                            np.testing.assert_array_equal(program.invoke(feed).outputs["y"], x[index])
                        self.assertEqual(program.status, "ready")

    def test_stream_goes_on(self):
        x = np.arange(32, dtype=np.float32).reshape(4, 8)
        with tempfile.TemporaryDirectory() as folder:
            bundle = self.compile(folder, policy="host-checkpoint", state=(("x", "y"),))
            with Session(bundle, folder + "/state", initial={"x": x}) as s:
                cursor, out = s.step(s.cursor, {"i": np.array([1, 2, 3, 0])})
                with self.assertRaisesRegex(DeviceFault, "index_out_of_range"):
                    s.step(cursor, {"i": np.array([7, 0, 0, 0])})
                self.assertEqual((s.cursor, s.phase, s.uncertain), (cursor, "idle", False))
                _, out = s.step(cursor, {"i": np.array([1, 2, 3, 0])})
                np.testing.assert_array_equal(out["y"], x[[2, 3, 0, 1]])
