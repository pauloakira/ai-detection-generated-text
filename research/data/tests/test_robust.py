"""Choosing between weight mixes: no downloads, no Modal, no SSD.

    cd research/data && .venv/bin/python -m unittest tests.test_robust -v
"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import torch

from pipeline.bench.holdout import assign, link_groups
from pipeline.robust import eligible, pick, rule
from pipeline.robust_modal import mix, parse_specs


class TestSpecs(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_specs("X=0.25*S+0.75*run/avg;Y=1*A"),
                         {"X": {"S": 0.25, "run/avg": 0.75}, "Y": {"A": 1.0}})

    def test_weights_must_sum_to_one(self):
        with self.assertRaises(ValueError):
            parse_specs("X=0.5*S+0.6*A")

    def test_mix_is_the_weighted_average(self):
        a, b = {"w": torch.tensor([0.0, 2.0])}, {"w": torch.tensor([4.0, 2.0])}
        torch.testing.assert_close(mix([a, b], [0.75, 0.25])["w"], torch.tensor([1.0, 2.0]))
        with self.assertRaises(ValueError):
            mix([a, {"v": b["w"]}], [0.5, 0.5])


class TestSplit(unittest.TestCase):
    def test_paired_groups_go_to_different_parts(self):
        g = pd.Series([f"g{i}" for i in range(40)])
        score = pd.Series(np.linspace(0, 1, 40))
        part = assign(g, score)
        order = sorted(g, key=lambda k: -score[int(k[1:])])
        for i in range(0, 40, 2):
            self.assertNotEqual(part[order[i]], part[order[i + 1]])

    def test_a_reworded_copy_joins_its_source(self):
        a = "spectral analysis of turbulent plasma heating inside narrow magnetic confinement devices"
        b = "analysis of turbulent plasma heating inside magnetic confinement devices using spectral tools"
        c = "ancient pottery fragments reveal trading routes between coastal villages and inland towns"
        d = "pottery fragments from ancient coastal villages reveal trading routes toward inland towns"
        filler = [f"unrelated{w} words{w} here{w}" for w in "abcdefghijklmnop"]
        g = link_groups([a, b, c, d] + filler)
        self.assertEqual(g[0], g[1])
        self.assertEqual(g[2], g[3])
        self.assertNotEqual(g[0], g[2])


def row(polished=0.05, tpr=0.7, fpr1=0.0, fpr5=0.04):
    s = {"fpr1": fpr1, "fpr5": fpr5}
    return {"polished": polished, "tpr": tpr, "raid_slice": s, "detectrl": s}


class TestRule(unittest.TestCase):
    def test_polished_limit_is_hard(self):
        self.assertTrue(eligible(row(0.062), row()))
        self.assertFalse(eligible(row(0.0626), row(0.08)))

    def test_clean_limit_allows_the_live_rate(self):
        self.assertTrue(eligible(row(fpr5=0.053), row(fpr5=0.054)))
        self.assertFalse(eligible(row(fpr5=0.055), row(fpr5=0.054)))
        self.assertFalse(eligible(row(fpr1=0.011), row()))

    def test_best_eligible_wins_and_none_is_possible(self):
        r = {"LIVE": row(tpr=0.9), "a": row(tpr=0.8), "b": row(tpr=0.95, polished=0.2)}
        for k, v in r.items():
            v["eligible"] = eligible(v, r["LIVE"])
        self.assertEqual(pick(r), "a")
        r["a"]["eligible"] = False
        self.assertIsNone(pick(r))


class TestVerdict(unittest.TestCase):
    def case(self, polished=0.05, auroc=0.97, verdict="better", polished_all=0.05, fpr5=0.04):
        def m(a, p, f):
            b = {"auroc": a, "tpr1": 0.8, "fpr1": 0.0, "fpr5": f}
            return {"polished": p, "raid_slice": b, "detectrl": b}
        pair = {"detectrl": {"auroc": {"verdict": verdict}}}
        return rule({"LIVE": m(0.96, 0.06, 0.04), "NEW": m(auroc, polished, fpr5)}, polished_all, pair)

    def test_each_rule_can_fail_alone(self):
        self.assertTrue(self.case()["pass"])
        for kw in ({"polished": 0.063}, {"polished_all": 0.063}, {"auroc": 0.959},
                   {"verdict": "narrow gain (unproven)"}, {"fpr5": 0.051}):
            self.assertFalse(self.case(**kw)["pass"], kw)


if __name__ == "__main__":
    unittest.main()
