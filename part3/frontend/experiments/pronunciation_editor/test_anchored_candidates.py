import unittest

from .anchored_candidates import candidates, execute


class TestAnchoredCandidates(unittest.TestCase):
    def test_only_the_chosen_group_changes_in_a_multinumber_reply(self):
        text="குறியீடு 00804; தொகை ₹2.5 cr."
        groups=candidates(text,"ta")
        a=next(g for g in groups if g["source"]=="00804");b=next(g for g in groups if g["source"]=="₹2.5 cr")
        self.assertEqual({p["operation"] for p in b["plans"]},{"MONEY"})
        digit=next(p for p in a["plans"] if p["operation"]=="DIGITS")
        self.assertEqual(digit["fact"]["digits"],"00804")
        self.assertTrue(execute(text,"ta",a,digit).endswith("; தொகை ₹2.5 cr."))
        self.assertTrue(execute(text,"ta",b,b["plans"][0]).startswith("குறியீடு 00804; தொகை "))
        with self.assertRaises(ValueError):
            execute(text.replace("00804","00805"),"ta",a,digit)
