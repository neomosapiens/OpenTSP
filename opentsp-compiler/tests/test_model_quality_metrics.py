"""Independent metric controls detect corrupt candidates and incomplete runs."""
import copy
import math
import unittest
import numpy as np


class ModelQualityMetrics(unittest.TestCase):
    def test_cross_entropy_and_perplexity_match_scalar_oracle(self):
        from tspc.quality import measure_logits,enforce_metrics
        logits=np.array([[2.,0.],[0.,2.]],np.float32)
        metrics=measure_logits(logits,logits,np.array([0,1],np.int64))
        nll=math.log1p(math.exp(-2.))
        self.assertAlmostEqual(metrics['candidate_nll'],nll)
        self.assertAlmostEqual(metrics['candidate_perplexity'],math.exp(nll))
        self.assertEqual(metrics['top1_agreement'],1.)
        self.assertEqual(metrics['perplexity_ratio'],1.)
        enforce_metrics(metrics,dict(max_abs=0.,mean_abs=0.,min_cosine=.999999,
                        min_top1_agreement=1.,max_perplexity_ratio=1.))

    def test_changed_logits_fail_predeclared_policy(self):
        from tspc.quality import measure_logits,enforce_metrics
        from model_quality_policy import policy
        logits=np.array([[2.,0.],[0.,2.]],np.float32)
        metrics=measure_logits(logits[:,::-1],logits,np.array([0,1],np.int64))
        with self.assertRaisesRegex(AssertionError,'quality'):enforce_metrics(metrics,policy()['fp32_thresholds'])

    def test_nonfinite_empty_wrong_shape_and_wrong_targets_refuse(self):
        from tspc.quality import measure_logits
        value=np.array([[2.,0.]],np.float32);targets=np.array([0],np.int64)
        cases=[(value[:0],value[:0],targets[:0]),(value,value[:,:1],targets),
               (value,np.full_like(value,np.nan),targets),(value,value,np.array([2],np.int64)),
               (value,value,np.array([.5])),(value,value,targets[:0])]
        for candidate,reference,labels in cases:
            with self.subTest(candidate=candidate,reference=reference,labels=labels),self.assertRaises(ValueError):
                measure_logits(candidate,reference,labels)

    def test_incomplete_corpus_layers_vocabulary_or_cleanup_cannot_publish_success(self):
        from tspc.quality import validate_evidence
        from model_quality_policy import policy
        p=policy();tokens=[[1]*15 for _ in p['texts']];positions=sum(len(ids)-1 for ids in tokens)
        report=dict(texts=list(p['texts']),checkpoint_identity=p['checkpoint_identity'],model=dict(p['model']),token_ids=tokens,
                    compared_positions=positions,compiled_layers=8,output_vocabulary=50257,
                    cleanup_complete=True,state_comparisons=positions*8*2,
                    native_cycles=[1]*positions,step_wall_seconds=[.01]*positions)
        validate_evidence(report,p)
        cases=[dict(compiled_layers=7),dict(output_vocabulary=32),dict(compared_positions=positions-1),
               dict(cleanup_complete=False),dict(state_comparisons=0),dict(token_ids=tokens[:1]),
               dict(checkpoint_identity='0'*64),dict(texts=['wrong']*4),dict(native_cycles=[True]*positions)]
        for change in cases:
            bad=copy.deepcopy(report);bad.update(change)
            with self.subTest(change=change),self.assertRaises(AssertionError):validate_evidence(bad,p)


if __name__=='__main__':unittest.main()
