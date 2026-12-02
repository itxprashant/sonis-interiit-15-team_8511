import unittest
from copy import deepcopy

from .role_cycle import ARMS, FULL, PHASE, PILOT, argv, full_seconds, validate_job
from .role_study import admission


class RoleContinuationChecks(unittest.TestCase):
    def test_requested_wall_uses_measurements_never_scores(self):
        r={"complete": True,"pilot": True,"seconds": 65,"counts": {"development": 72,"exposed_context": 24,"exposed_numeric": 24},
               "performance": {a:{"steps": 3,"fit_seconds": 4,"eval_seconds": 1} for a in ARMS},"reference_seconds": 4,"report_seconds": 1}
        self.assertEqual(full_seconds(70,r),2220)
        r["results"]={"bad_score":"irrelevant"};self.assertEqual(full_seconds(70,r),2220)
        for which,val in (("fit_seconds",float("nan")),("eval_seconds",61),("steps",2)):
            bad=deepcopy(r);bad["performance"][ARMS[0]][which]=val
            with self.assertRaises(ValueError):full_seconds(70,bad)

    def test_changed_command_or_request_and_ambiguous_submission_rejected(self):
        for pilot in (True,False):
            run=PILOT if pilot else FULL
            j={"run_id": run,"git_sha": "pinned","queue": "standard","ngpus": 1,"phase": PHASE[0 if pilot else 1],"command": argv("/w",pilot),
                "remote_run": "/w/runs/"+run,"state": "Q","job_id": "123.sh","requested_seconds": 440}
            validate_job(j,"pinned","/w",pilot)
            for change in ({"command": argv("/w",not pilot)},{"state": "submitting"},{"job_id": None},{"git_sha": "different"}):
                with self.assertRaises(ValueError):validate_job(dict(j,**change),"pinned","/w",pilot)

    def test_advancement_requires_identifier_quantity_and_guard_not_pilot_accuracy(self):
        rol=lambda n,m:{"correct": n+m,"by_role": {"DIGITS":{"correct": n},"QUANTITY":{"correct": m}}}
        h={"development": {"lang:ta":rol(20,30),"lang:en":rol(12,15),"lang:hi":rol(14,18)},
               "exposed_numeric": {l:{"correct": 99} for l in ("en","hi","ta")}}
        a=deepcopy(h);a["development"]["lang:ta"]=rol(25,30)
        res={"broad_head":h,"broad_adapter":a,**{n:h for n in ("index_original","index_consistency","index_augmentation")}}
        cmp={"broad_adapter-minus-broad_head":{"ta":{"ci95":[.01,.15]}}}
        self.assertFalse(admission(res,cmp,True)["eligible_for_separate_confirmation"])
        self.assertTrue(admission(res,cmp,False)["eligible_for_separate_confirmation"])
        a["exposed_numeric"]["hi"]["correct"]=98
        self.assertFalse(admission(res,cmp,False)["eligible_for_separate_confirmation"])
