"""Check pairwise probabilities independently from majority-vote decisions."""
import json
import numpy as np
from onnx.reference.ops.aionnxml.op_svm_classifier import multiclass_probability

from compiler_feature_execution import arguments, run


def cases():
    for n in (2, 3, 4):
        pairs = n * (n - 1) // 2
        samples = np.array([[1., 3.], [0., 0.], [-2., 0.]], np.float32)
        labels = np.arange(5, 5 + n, dtype=np.int64)
        # All pairs have margin x[0]. A positive value votes for the
        # lower numbered class, and ties vote for the higher one.
        pred = np.where(samples[:, 0] > 0, labels[0], labels[-1])
        a = dict(vectors_per_class=[1] * n, support_vectors=[1., 0.] * n, rho=[0.] * pairs,
                 coefficients=[.5] * (n * (n - 1)), classlabels_ints=labels.tolist())
        if n == 2:
            a.update(prob_a=[-1.], prob_b=[.25])
            p = 1 / (1 + np.exp(.25 - samples[:, 0]))
            expected = np.stack([multiclass_probability(2, np.array([[0., v], [1.-v, 0.]], "f")) for v in p])
        else:
            a.update(prob_a=[0.] * pairs, prob_b=[0.] * pairs)
            expected = np.full((3, n), 1. / n, "f")
        yield str(n), [samples], [("SVMClassifier", ["x0"], a, [pred, expected])]


if __name__ == "__main__":
    args = arguments()
    records = [run(args, *item, precise=False) for item in cases()]
    args.report.write_text(json.dumps(records) + "\n")
    assert len(records) == 3 and all(r["matched"] for r in records), "raw margins replaced calibrated class scores"
