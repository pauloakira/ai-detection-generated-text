"""Three fresh seeds: mean rule, worst-seed limit and ship pick (docs 17.23.2 and 17.24)."""
import json
import unittest

from pipeline import humanise1 as H1
from pipeline import humanise2 as H2


def _live() -> dict:
    return {"polished@1": .067, "edited_ai@1": .464,
            "kinds@1": {"direct_prompt": .823, "paraphrase_polish_llm": .729},
            "raid": {"auroc": .9847, "tpr1": .850, "fpr1": .004, "fpr5": .036},
            "humanised_ai@1": .383, "humanised_gain": 0.0, "humanised_human@1": .039,
            "polished_ai_without_claude_instant": .84}


def _seed(**kw) -> dict:
    r = {"polished@1": .02, "edited_ai@1": .65,
         "kinds@1": {"direct_prompt": .825, "paraphrase_polish_llm": .71},
         "raid": {"auroc": .984, "tpr1": .87, "fpr1": .005, "fpr5": .045},
         "humanised_ai@1": .75, "humanised_gain": .37, "humanised_human@1": .01,
         "polished_ai_without_claude_instant": .85}
    for k, v in kw.items():
        if k in ("fpr1", "fpr5", "auroc", "tpr1"):
            r["raid"] = dict(r["raid"], **{k: v})
        elif k in ("direct_prompt", "paraphrase_polish_llm"):
            r["kinds@1"] = dict(r["kinds@1"], **{k: v})
        else:
            r[k] = v
    return r


class Recipe(unittest.TestCase):
    def test_same_recipe_new_seeds(self):
        runs = json.loads(H2.runs())
        self.assertEqual(list(runs), ["H16", "H17", "H18"])
        for n, s in zip(runs, H2.SEEDS):
            self.assertEqual({k: v for k, v in runs[n].items() if k != "seed"}, H1.RECIPE)
            self.assertEqual(runs[n]["seed"], s)
        self.assertTrue(set(H2.SEEDS).isdisjoint(H2.OLD))


class Worst(unittest.TestCase):
    def test_good_seed_passes(self):
        self.assertTrue(all(H2.worst_checks(_seed(), _live()).values()))

    def test_limits(self):
        L = _live()
        cases = {"polished human ≤ 7.0 %": ("polished@1", .071, .07),
                 "polished AI ≥ live − 6": ("paraphrase_polish_llm", .729 - .061, .729 - .06),
                 "RAID human, 5 % point ≤ 7 % or live + 2": ("fpr5", .071, .07),
                 "humanised AI ≥ live + 5": ("humanised_gain", .049, .05)}
        for check, (k, bad, edge) in cases.items():
            self.assertFalse(H2.worst_checks(_seed(**{k: bad}), L)[check], check)
            self.assertTrue(H2.worst_checks(_seed(**{k: edge}), L)[check], check)

    def test_live_rate_raises_the_limit(self):
        L = _live()
        L["raid"] = dict(L["raid"], fpr5=.06)
        self.assertTrue(H2.worst_checks(_seed(fpr5=.079), L)["RAID human, 5 % point ≤ 7 % or live + 2"])
        self.assertFalse(H2.worst_checks(_seed(fpr5=.081), L)["RAID human, 5 % point ≤ 7 % or live + 2"])


class Ship(unittest.TestCase):
    @staticmethod
    def _R(ok: dict, edited: dict) -> dict:
        return {n: {"checks": {"a": True, "b": ok[n]}, "edited_ai@1": edited[n]} for n in ok}

    def test_closest_to_mean_not_highest(self):
        R = self._R({"H16": True, "H17": True, "H18": True}, {"H16": .70, "H17": .66, "H18": .62})
        self.assertEqual(H2.ship_pick(R, H2.names(), .66), "H17")

    def test_only_seeds_that_pass_alone(self):
        R = self._R({"H16": True, "H17": False, "H18": False}, {"H16": .70, "H17": .66, "H18": .62})
        self.assertEqual(H2.ship_pick(R, H2.names(), .66), "H16")

    def test_tie_goes_to_lower_seed(self):
        R = self._R({"H16": True, "H17": True, "H18": False}, {"H16": .68, "H17": .64, "H18": .66})
        self.assertEqual(H2.ship_pick(R, H2.names(), .66), "H16")

    def test_none(self):
        R = self._R({"H16": False, "H17": False, "H18": False}, {"H16": .7, "H17": .7, "H18": .7})
        self.assertIsNone(H2.ship_pick(R, H2.names(), .7))

    def test_decide_needs_all_three_parts(self):
        R = self._R({"H16": True, "H17": True, "H18": True}, {"H16": .7, "H17": .66, "H18": .62})
        for n in R:
            R[n]["worst"] = {"x": True}
        mean = {"checks": {"a": True}, "edited_ai@1": .66}
        self.assertEqual(H2.decide(R, mean, H2.names())["ships"], "H17")
        R["H18"]["worst"] = {"x": False}
        self.assertIsNone(H2.decide(R, mean, H2.names())["ships"])
        R["H18"]["worst"] = {"x": True}
        self.assertIsNone(H2.decide(R, {"checks": {"a": False}, "edited_ai@1": .66}, H2.names())["ships"])


class Mean(unittest.TestCase):
    def test_plain_mean(self):
        m = H2._mean([_seed() | {"polished@1": .01}, _seed() | {"polished@1": .04},
                      _seed() | {"polished@1": .07}])
        self.assertAlmostEqual(m["polished@1"], .04)
        self.assertAlmostEqual(m["raid"]["fpr5"], .045)

    def test_mean_can_pass_where_a_seed_fails(self):
        L = _live()
        rs = [_seed(paraphrase_polish_llm=v) for v in (.66, .73, .74)]
        m = H2._mean(rs) | {"edited_gain_ci": [.1, .2], "humanised_gain_ci": [.2, .5]}
        self.assertTrue(H1.all_checks(m, L)["polished AI ≥ live − 3 points"])
        r0 = rs[0] | {"edited_gain_ci": [.1, .2], "humanised_gain_ci": [.2, .5]}
        self.assertFalse(H1.all_checks(r0, L)["polished AI ≥ live − 3 points"])


if __name__ == "__main__":
    unittest.main()
