import unittest

from frontend.editor.facts import plans

from .program_bias import multi_positive_ce, offset_indices

try:
    import torch
except ImportError:
    torch=None


def test_offset_features_follow_legal_operations_under_reordering():
    choices=plans('Pay ₹2.5 cr today.','en')
    a=offset_indices('en',choices,per_language=False)
    assert offset_indices('hi',choices,per_language=False)==a
    assert offset_indices('ta',choices[::-1],per_language=True)==offset_indices('ta',choices,per_language=True)[::-1]
    # Alternative realizations of one operation share its source-only offset.
    for i,left in enumerate(choices):
        for j,right in enumerate(choices):
            assert (a[i]==a[j])==(left['operation']==right['operation'])


@unittest.skipIf(torch is None,'allocated torch required')
class BiasLossTests(unittest.TestCase):
    def test_vectorized_loss_preserves_multi_positive_supervision_and_task_weights(self):
        from frontend.editor.model import text_loss
        scores=torch.tensor([[.1,.6,.7,100.],[.8,.4,.1,100.]],dtype=torch.float64,requires_grad=True)
        legal=torch.tensor([[True,True,True,False]]*2)
        good=torch.tensor([[False,True,True,False],[True,False,False,False]])
        weights=torch.tensor([1/3,2/3],dtype=torch.float64)
        actual=multi_positive_ce(scores,legal,good,weights)
        expected=text_loss([scores[0,:3],scores[1,:3],scores[1,:3]],[[1,2],[0],[0]])
        self.assertTrue(torch.allclose(actual,expected,atol=1e-12))
        actual.backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertTrue(torch.equal(scores.grad[:,-1],torch.zeros(2,dtype=torch.float64)))

    def test_illegal_or_missing_positive_targets_cannot_supply_a_fit(self):
        scores=torch.zeros(1,3,dtype=torch.float64)
        legal=torch.tensor([[True,True,False]])
        for good in (torch.tensor([[False,False,False]]),torch.tensor([[False,False,True]])):
            with self.assertRaises(ValueError):
                multi_positive_ce(scores,legal,good,torch.ones(1,dtype=torch.float64))
