"""Unit tests for pipeline.bench with tiny fixtures (no downloads, no models, no Modal).

    cd research/data && .venv/bin/python -m unittest tests.test_bench -v
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.bench import budget as B
from pipeline.bench import data, leak, metrics, score


class TestBudget(unittest.TestCase):
    def test_n_windows_matches_textnorm(self):
        from pipeline.textnorm import windows
        for n in (0, 1, 399, 400, 401, 750, 751, 1200, 5000):
            text = " ".join(["w"] * n)
            self.assertEqual(B.n_windows(n), len(windows(text)), n)

    def test_make_shards_cover_everything_once(self):
        wins = {"a": [1] * 10 + [5], "b": [3, 3, 3]}
        sh = B.make_shards(wins, shard_windows=4)
        for b, w in wins.items():
            got = sorted((s.start, s.stop) for s in sh if s.bench == b)
            covered = [i for s0, s1 in got for i in range(s0, s1)]
            self.assertEqual(covered, list(range(len(w))))
        self.assertTrue(all(s.windows <= 4 or s.stop - s.start == 1 for s in sh))

    def test_timing_refuses_small_cap(self):
        with self.assertRaises(B.BudgetError):
            B.plan_timing("L4", 0.1)
        with self.assertRaises(B.BudgetError):
            B.plan_timing("L4", 0)
        p = B.plan_timing("L4", 2.0)
        self.assertLessEqual(p.ceiling_usd, 2.0)

    def test_full_projection_and_ceiling(self):
        wins = {"x": [1] * 100_000}
        t = {"gpu": "L4", "windows_per_s": 100.0, "load_s": 60}
        # 1000 s of scoring ~ $0.29: fits $3, ceiling enforced
        p = B.plan_full(wins, t, "L4", 2, 3.0, prep_spent_usd=0.05, shard_windows=20_000)
        self.assertLessEqual(p.ceiling_usd, 3.0)
        self.assertGreaterEqual(p.shard_timeout_s, 200 * B.TIMEOUT_FACTOR)
        self.assertAlmostEqual(p.projected_usd,
                               0.05 + (1000 + 2 * 60) * B.gpu_rate("L4"), places=6)
        with self.assertRaises(B.BudgetError):     # projection x safety over the cap
            B.plan_full(wins, t, "L4", 2, 0.3, prep_spent_usd=0.05)
        with self.assertRaises(B.BudgetError):     # timing from another GPU type
            B.plan_full(wins, {**t, "gpu": "A10"}, "L4", 2, 3.0, prep_spent_usd=0.0)

    def test_running_spend_stops(self):
        p = B.plan_full({"x": [1] * 1000}, {"gpu": "L4", "windows_per_s": 10.0, "load_s": 10},
                        "L4", 1, 2.0, 0.0, shard_windows=100)
        rs = B.RunningSpend(p, 2.0, 0.0)
        self.assertTrue(rs.may_continue(1))
        rs.add(2.0 / p.rate_per_s)      # measured spend reaches the cap
        self.assertFalse(rs.may_continue(1))


class TestMetrics(unittest.TestCase):
    def _df(self, n=400, seed=0):
        rng = np.random.default_rng(seed)
        h = rng.uniform(0, 0.6, n)
        a = rng.uniform(0.4, 1.0, n)
        d = pd.DataFrame({
            "bench": "raid_slice", "text_id": [f"t{i}" for i in range(2 * n)],
            "label": [0] * n + [1] * n,
            "generator": ["human"] * n + ["gpt2", "mistral"] * (n // 2),
            "domain": (["news", "books"] * n),
            "attack": ["none"] * (2 * n), "subset": "", "n_words": rng.integers(20, 900, 2 * n),
            "fused": np.r_[h, a]})
        for c in ("p_lm_features_gpt2", "p_modernbert", "p_classical_tfidf"):
            d[c] = d.fused
        d["band"] = "x"
        return d

    def test_threshold_at_fpr(self):
        h = np.arange(100) / 100
        t = metrics.threshold_at_fpr(h, 0.05)
        self.assertLessEqual((h >= t).mean(), 0.05)
        self.assertGreaterEqual((h >= np.nextafter(h[94], -1)).mean(), 0.05)

    def test_summarise(self):
        d = self._df()
        s = metrics.summarise(d, {0.01: 0.9, 0.05: 0.55})
        f = s["detectors"]["fused"]
        self.assertGreater(f["auroc"], 0.8)
        self.assertLessEqual(f["bench@0.05"]["tpr"], 1.0)
        self.assertIn("raid_protocol@0.05", f)
        self.assertAlmostEqual(s["ours"][0.05]["fpr_clean_humans"],
                               float((d[d.label == 0].fused >= 0.55).mean()))
        bands = {r["length_band"] for r in s["by"]["length_band"]}
        self.assertTrue(bands <= {"0-100", "101-200", "201-300", "301-400", ">400"})

    def test_raid_protocol_per_domain(self):
        d = self._df()
        d.loc[(d.label == 0) & (d.domain == "news"), "fused"] += 0.3  # news humans score higher
        r = metrics.raid_protocol(d, "fused", 0.05)
        self.assertGreater(r["thresholds"]["news"], r["thresholds"]["books"])

    def test_raid_predictions_format(self):
        d = pd.DataFrame({"bench": "raid_test", "text_id": ["a", "b"], "fused": [0.3, np.nan]})
        with tempfile.TemporaryDirectory() as tmp:
            info = metrics.raid_predictions(d, Path(tmp) / "p.json")
            recs = json.loads((Path(tmp) / "p.json").read_text())
        self.assertEqual(recs, [{"id": "a", "score": 0.3}, {"id": "b", "score": 0.0}])
        self.assertEqual(info["n_unscored_as_zero"], 1)

    def test_evaluate_independent_view_drops_leaks(self):
        d = self._df()
        d["leak_exact"] = False
        d["leak_near"] = d.index < 10
        d["leak_split"] = np.where(d.index < 10, "train", "")
        r = metrics.evaluate({"raid_slice": d}, {0.01: 0.9, 0.05: 0.55}, {})
        b = r["benches"]["raid_slice"]
        self.assertEqual(b["leak"]["excluded_from_independent"], 10)
        self.assertEqual(b["independent"]["n_texts"], len(d) - 10)
        md = metrics.markdown(r, {"calibration": "x", "run_id": "t", "mode": "test", "created": ""})
        self.assertIn("raid_slice", md)


class TestLeak(unittest.TestCase):
    A = ("the quick brown fox jumps over the lazy dog while the cat sleeps on a warm mat "
         "near the old wooden door of the farmhouse at the edge of the quiet village ") * 3

    def test_signature_near_duplicate(self):
        s1 = leak.signature(self.A)
        s2 = leak.signature(self.A.replace("lazy", "sleepy", 1))
        s3 = leak.signature("completely different words about protein folding and enzymes " * 5)
        self.assertGreaterEqual((s1 == s2).mean(), leak.NEAR_JACCARD)
        self.assertLess((s1 == s3).mean(), 0.2)
        self.assertTrue((leak.signature(self.A) == s1).all())

    def test_index_severity(self):
        from pipeline.textnorm import normalise
        w = normalise(self.A)
        other = normalise("unrelated text about rivers mountains and ancient trade routes " * 6)
        idx = leak.LeakIndex(
            np.array([leak.exact_hash(w), leak.exact_hash(w), leak.exact_hash(other)], dtype=np.uint64),
            np.stack([leak.signature(w), leak.signature(w), leak.signature(other)]),
            np.array(["test", "train", "calib"]))
        r = idx.check_texts(pd.Series([self.A, self.A.replace("quiet", "calm", 1),
                                       "nothing in common with the index " * 10]))
        self.assertEqual(list(r.leak_exact), [True, False, False])
        self.assertEqual(list(r.leak_near), [True, True, False])
        self.assertEqual(list(r.leak_split), ["train", "train", ""])


class FakeCal:
    thresholds = {0.01: 0.9, 0.05: 0.5}

    def detector_probs(self, f, texts):
        p = pd.DataFrame(index=f.index)
        for d in score.DETECTORS:
            p[d] = f["x"].values
        p["fused"] = f["x"].values
        return p

    def band(self, p):
        return score.Calibration.band(self, p)


class TestScore(unittest.TestCase):
    def test_score_texts_dedup_and_windows(self):
        calls = []

        def feats(texts):
            calls.append(len(texts))
            return pd.DataFrame({"x": [min(1.0, len(t.split()) / 1000) for t in texts]})

        long = " ".join(["alpha", "beta", "gamma", "delta", "omega"][i % 5] for i in range(900))  # 3 windows
        df = pd.DataFrame({"text_id": ["a", "b", "c", "d"], "label": [1, 1, 0, 0],
                           "text": ["hello there friend " * 50, "hello there friend " * 50,
                                    long, "123 456 789 000"]})
        s = score.score_texts(df, FakeCal(), feats, log=lambda m: None).set_index("text_id")
        self.assertEqual(sum(calls), 1 + 3)        # duplicate scored once; digits unscorable
        self.assertEqual(s.loc["a", "fused"], s.loc["b", "fused"])
        self.assertEqual(s.loc["c", "n_windows"], 3)
        self.assertTrue(math.isnan(s.loc["d", "fused"]))
        self.assertEqual(s.loc["d", "band"], "unscored")
        self.assertNotIn("text", s.columns)
        self.assertEqual(s.loc["c", "n_words"], 900)


class TestData(unittest.TestCase):
    def test_mage_parse(self):
        d = pd.DataFrame({"text": ["a", "b", "c", "d"], "label": [1, 0, 0, 1],
                          "src": ["xsum_human", "xsum_machine_topical_gpt-3.5-trubo",
                                  "cmv_human_para", "sci_gen_human"]})
        p = data._mage_parse(d)
        self.assertEqual(list(p.human), [True, False, False, True])
        self.assertEqual(list(p.dom), ["xsum", "xsum", "cmv", "sci_gen"])
        self.assertEqual(list(p.gen), ["human", "gpt-3.5-trubo", "human_para", "human"])

    def test_detectrl_mapping(self):
        rows = [{"text": "h", "label": "human", "data_type": "story", "llm_type": "ChatGPT"},
                {"text": "a", "label": "llm", "data_type": "direct_prompt", "llm_type": "ChatGPT"},
                {"text": "p", "label": "llm", "data_type": "paraphrase_dipper_llm",
                 "llm_type": "Claude-instant"}]
        with tempfile.TemporaryDirectory() as tmp:
            path = "Multi_Domain/multi_domains_arxiv_test.json"
            f = Path(tmp) / "detectrl" / data.SOURCES["detectrl"]["commit"] / path
            f.parent.mkdir(parents=True)
            f.write_text(json.dumps(rows))
            old = data.DETECTRL_FILES
            data.DETECTRL_FILES = [path]
            try:
                d = data.load("detectrl", Path(tmp))
            finally:
                data.DETECTRL_FILES = old
        self.assertEqual(list(d.label), [0, 1, 1])
        self.assertEqual(list(d.generator), ["human", "ChatGPT", "Claude-instant"])
        self.assertEqual(list(d.attack), ["none", "none", "paraphrase_dipper_llm"])
        self.assertEqual(list(d.domain), ["writing_prompt", "arxiv", "arxiv"])


if __name__ == "__main__":
    unittest.main()
