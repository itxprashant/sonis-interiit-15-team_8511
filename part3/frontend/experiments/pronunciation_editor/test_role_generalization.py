import unittest
from collections import Counter
from copy import deepcopy

from dataset_generation.data.pronunciation_editor.role_constructions import (
    audit,
    edges,
    generate,
)
from eval.experiments.pronunciation_editor.role_report import summarize
from frontend.editor.facts import atoms, plans, realize

from .program_choice import request
from .role_adaptation import capture, lo_ra, restore
from .role_lexical import features, fit, predict

try:
    import torch
except ImportError:
    torch=None


class ConstructionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.groups=generate({13278,48592})

    def test_identical_surface_and_words_under_opposite_roles_and_no_gold_in_prompt(self):
        for cell in self.groups["dev"]:
            for i,j,_ in edges(cell)[2:]:
                a,b=cell["rows"][i],cell["rows"][j]
                bag=lambda r: Counter(x["text"] for x in atoms(r["text"]))
                self.assertEqual(bag(a),bag(b));self.assertNotEqual(a["target_fact"],b["target_fact"])
                req=request(a)
                self.assertEqual(req["messages"], request(dict(a,target_fact=None,target_operation="MONEY",family="poison",id="bogus"))["messages"])
                self.assertEqual({p["operation"] for p in req["legal_plans"]},{"COPY","QUANTITY","DIGITS"})

    def test_rejects_pack_with_wrong_value_or_duplicate_source(self):
        self.assertEqual(audit(self.groups)["dev"]["rows"],576)
        bad=deepcopy(self.groups);bad["dev"][0]["rows"][0]["target_fact"]={"kind":"identifier","digits":"111"}
        with self.assertRaises(ValueError):audit(bad)
        bad=deepcopy(self.groups);bad["narrow"][0]=bad["narrow"][1]
        with self.assertRaises(ValueError):audit(bad)

    def test_zero_insertion_survives_executor_and_lexical_features_ignore_the_number(self):
        for lang in ("en","hi","ta"):
            c=next(c for c in self.groups["dev"] if c["lang"]==lang and c["relation"]["kind"]=="leading_zero")
            a,b,_,_=c["rows"];self.assertEqual(b["target_fact"]["digits"],"0"+a["target_fact"]["digits"])
            self.assertEqual(features(a["text"],lang),features(b["text"],lang))
            for r in (a,b):
                p=next(p for p in plans(r["text"],lang) if p["operation"]=="DIGITS")
                self.assertEqual(p["fact"],r["target_fact"]);self.assertNotEqual(realize(r["text"],lang,p),r["text"])

    def test_reporting_cannot_omit_or_reorder_a_role(self):
        cells=self.groups["dev"][:2];p=predict(cells,fit(self.groups["broad"][:8]))
        score=summarize(cells,p);self.assertEqual(score["all"]["pairs"]["context"]["n"],4)
        with self.assertRaises(ValueError):summarize(cells,p[:-1])
        with self.assertRaises(ValueError):summarize(cells,p[::-1])


@unittest.skipUnless(torch is not None and torch.cuda.is_available(),"allocated CUDA required")
class AdapterChecks(unittest.TestCase):
    def test_zero_init_learns_inside_projection_with_frozen_base_and_restorable_state(self):
        torch.manual_seed(4);torch.cuda.manual_seed_all(4)
        lin=torch.nn.Linear(16,8,bias=False,device="cuda",dtype=torch.bfloat16);w=lin.weight.clone()
        layer=lo_ra(lin,rank=2);params={"a":layer.a,"b":layer.b};start=capture(params)
        x=torch.randn(4,3,16,device="cuda",dtype=torch.bfloat16);y=lin(x);layer.enabled=True
        self.assertTrue(torch.equal(y,layer(x))); opt=torch.optim.SGD(params.values(),lr=.5)
        layer(x).float().square().mean().backward();self.assertGreater(float(layer.b.grad.abs().max()),0.)
        self.assertIsNone(lin.weight.grad);opt.step();new=capture(params);updated=layer(x).detach()
        self.assertFalse(torch.equal(updated,y));self.assertTrue(torch.equal(w,lin.weight))
        layer.enabled=False;self.assertTrue(torch.equal(y,layer(x)));layer.enabled=True
        restore(params,start);self.assertTrue(torch.equal(y,layer(x)));restore(params,new);self.assertTrue(torch.equal(updated,layer(x)))

if __name__=="__main__":unittest.main()
