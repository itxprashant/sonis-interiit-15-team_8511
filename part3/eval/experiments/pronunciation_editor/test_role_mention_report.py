import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dataset_generation.data.pronunciation_editor.role_frames import ROLES
from dataset_generation.data.retrieval_research.supervision import write
from frontend.experiments.pronunciation_editor.role_mention_full import pilot_parity

from .role_mention_lexical import windows
from .role_mention_report import admission


class TestMentionReport(unittest.TestCase):
    def test_local_features_do_not_identify_digits_or_leak_other_role_text(self):
        a,b=ROLES["ta"]
        text=f"«{a}» என்றால் ௦௦௮௦௪; «{b}» அல்ல."
        self.assertEqual(windows(text,"ta"),windows(text.replace("௦௦௮௦௪","47"),"ta"))
        emitted=[k[-1] for f,_ in windows(text,"ta") for k in f]
        self.assertIn("என்றால்",emitted)
        self.assertFalse(any(k in a.split()+b.split() for k in emitted))

    def test_roundoff_cannot_hide_a_changed_pilot_decision(self):
        with TemporaryDirectory() as d:
            folder=Path(d);records=[{"id": "r","plans": [{},{}]}]
            old=np.asarray([[1.,1.00005]],dtype=np.float32);write(folder/"records.jsonl",records)
            np.savez(folder/"features.npz",base_logits=old)
            self.assertEqual(pilot_parity(folder,records,{"base_logits":old})["changed_legal_decisions"],0)
            with self.assertRaisesRegex(ValueError,"argmax"):
                pilot_parity(folder,records,{"base_logits":old[:,::-1]})

    def test_more_ids_cannot_override_quantity_or_matched_control(self):
        d={"lang:ta":{"by_role":{"DIGITS":{"correct":70},"QUANTITY":{"correct":86}}},"lang:hi":{"correct":127},"lang:en":{"correct":154}}
        b={"development":d,"exposed_context":{"ta":{"correct":189}}};s={"broad_head":b,"actual":deepcopy(b)}
        c={k:{"ta":{"ci95":[.01,.1]}} for k in ("actual-broad_head","actual-prototype")}
        self.assertTrue(all(admission(s,c,True).values()))
        c["actual-prototype"]["ta"]["ci95"][0]=0
        s["actual"]["development"]["lang:ta"]["by_role"]["QUANTITY"]["correct"]-=1
        result=admission(s,c,True)
        self.assertFalse(result["two_positive_tamil_family_intervals"])
        self.assertFalse(result["preserved_tamil_quantities"])
