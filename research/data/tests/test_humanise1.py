"""Stage 1 of the humanised round: plan shares, rule and checkpoint choice (docs 17.21)."""
import unittest
from collections import Counter

import numpy as np

from pipeline import humanise as H
from pipeline import humanise1 as H1


class Quota(unittest.TestCase):
    def test_exact_counts(self):
        for spec, n in ((H1.TRAIN_HUMANISERS, H1.N_PAIRS), (H1.NEW_WRITERS, H1.N_NEW)):
            q = H1._quota(spec)
            self.assertEqual(len(q), n)
            self.assertEqual(Counter(q), dict(spec))

    def test_spread(self):
        q = H1._quota(H1.TRAIN_HUMANISERS)
        first = Counter(q[:100])
        self.assertTrue(35 <= first["claude-haiku-5.5"] <= 45)

    def test_held_out_prompts_and_models(self):
        self.assertTrue(set(H.TRAIN_PROMPTS).isdisjoint(H.HELD_OUT_PROMPTS))
        train = {m for m, _ in H1.TRAIN_HUMANISERS} | {m for m, _ in H1.NEW_WRITERS}
        self.assertTrue(train.isdisjoint(H1.UNSEEN_CANDIDATES))
        self.assertFalse(any(m.startswith(("grok", "deepseek")) for m in train))


def _r(ok: bool, edited: float) -> dict:
    return {"checks": {"a": True, "b": ok}, "edited_ai@1": edited}


class Rule(unittest.TestCase):
    def test_both_seeds_must_pass(self):
        R = {"H14": _r(True, .5), "H15": _r(False, .6), "H14sel": _r(True, .4), "H15sel": _r(True, .4)}
        self.assertEqual(H1.eligible(R), {"R-last": False, "R-sel": True})
        self.assertEqual(H1.winner(R), "R-sel")

    def test_winner_by_mean_edited(self):
        R = {"H14": _r(True, .5), "H15": _r(True, .5), "H14sel": _r(True, .6), "H15sel": _r(True, .3)}
        self.assertEqual(H1.winner(R), "R-last")
        R["H15"] = _r(False, .5)
        self.assertEqual(H1.winner(R), "R-sel")

    def test_none(self):
        R = {n: _r(False, .9) for n in H1.names()}
        self.assertIsNone(H1.winner(R))

    def test_humanised_checks(self):
        import pandas as pd
        ids = [str(i) for i in range(100)]
        a = pd.DataFrame({"kind": "hum_ai", "id": ids, "flag1": np.arange(100) < 30, "flag5": False})
        f = a.assign(flag1=np.arange(100) < 45)
        hh = pd.DataFrame({"kind": "hum_human", "id": ids, "flag1": np.arange(100) < 5, "flag5": False})
        fr = pd.DataFrame({"kind": "fresh", "id": ids, "flag1": False, "flag5": False})
        r = H1.hum_checks(pd.concat([f, hh, fr]), pd.concat([a, hh, fr]))
        self.assertAlmostEqual(r["humanised_gain"], 0.15)
        self.assertGreater(r["humanised_gain_ci"][0], 0)
        self.assertAlmostEqual(r["humanised_human@1"], 0.05)


class SelectLoss(unittest.TestCase):
    def test_humans_count_three_times(self):
        # one human at logit +2 (wrong) costs three times one AI at logit -2 (wrong)
        s, y = np.array([2.0, -2.0]), np.array([False, True])
        w = np.where(y, 1.0, 3.0)
        nll = np.where(y, np.logaddexp(0, -s), np.logaddexp(0, s))
        self.assertAlmostEqual((w * nll)[0] / (w * nll)[1], 3.0)


if __name__ == "__main__":
    unittest.main()
