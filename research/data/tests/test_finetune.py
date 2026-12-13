"""Fine-tune plumbing with a tiny random ModernBERT (CPU; no downloads, no Modal).

    cd research/data && .venv/bin/python -m unittest tests.test_finetune -v
"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import torch

from pipeline.finetune import add_noise, batch_backward, param_groups, pull_to_start, two_class_head
from pipeline.train import XH_LEGACY_SHA, extra_human_logits


def tiny(labels: int):
    from transformers import AutoModelForSequenceClassification, ModernBertConfig

    torch.manual_seed(0)
    return AutoModelForSequenceClassification.from_config(ModernBertConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, pad_token_id=0, bos_token_id=1, eos_token_id=2, cls_token_id=1,
        sep_token_id=2, classifier_pooling="mean", num_labels=labels)).eval()


IDS = torch.randint(3, 64, (6, 12), generator=torch.Generator().manual_seed(1))


class TestHead(unittest.TestCase):
    def test_single_logit_becomes_two_classes_with_same_probability(self):
        m = tiny(1)
        with torch.no_grad():
            z = m(input_ids=IDS).logits[:, 0]
            lg = two_class_head(m)(input_ids=IDS).logits
        self.assertEqual(tuple(lg.shape), (6, 2))
        self.assertEqual(m.config.num_labels, 2)
        torch.testing.assert_close(lg.softmax(-1)[:, 1], z.sigmoid(), atol=1e-6, rtol=0)

    def test_converted_head_survives_save_and_load(self):
        import tempfile
        from transformers import AutoModelForSequenceClassification
        m = two_class_head(tiny(1))
        with tempfile.TemporaryDirectory() as d:
            m.save_pretrained(d)
            r = AutoModelForSequenceClassification.from_pretrained(d).eval()
        with torch.no_grad():
            torch.testing.assert_close(r(input_ids=IDS).logits, m(input_ids=IDS).logits)

    def test_other_heads(self):
        m = tiny(2)
        head = m.classifier
        self.assertIs(two_class_head(m).classifier, head)
        with self.assertRaises(ValueError):
            two_class_head(tiny(3))


class TestMicroBatch(unittest.TestCase):
    def test_accumulated_gradient_equals_weighted_mean_of_full_batch(self):
        y, cw = torch.tensor([0, 1, 1, 0, 1, 1]), torch.tensor([1.7, 0.6])
        rows = list(range(6))
        ref = tiny(2)
        loss = torch.nn.functional.cross_entropy(ref(input_ids=IDS).logits, y, weight=cw)
        loss.backward()
        for micro in (6, 4, 1):
            m = tiny(2)
            got = batch_backward(lambda p: m(input_ids=IDS[p]).logits, rows, y, cw, micro)
            self.assertAlmostEqual(got, loss.item(), places=5)
            for a, b in zip(m.parameters(), ref.parameters()):
                torch.testing.assert_close(a.grad, b.grad, atol=1e-5, rtol=1e-3)


class TestExtraHumanLogits(unittest.TestCase):
    X = pd.DataFrame({"win_id": ["a", "b"], "logit": [1.0, 2.0]})
    NEW = pd.DataFrame({"win_id": ["b", "a", "z"], "logit_1_minus_0": [20.0, 10.0, 0.0]})

    def test_stored_logits_only_for_the_model_that_made_them(self):
        np.testing.assert_array_equal(
            extra_human_logits(self.X, XH_LEGACY_SHA + "00", self.NEW), [1, 2])
        np.testing.assert_array_equal(extra_human_logits(self.X, "ffff", self.NEW), [10, 20])
        tagged = self.X.assign(mb_sha256="ffff")
        np.testing.assert_array_equal(extra_human_logits(tagged, "ffff", None), [1, 2])

    def test_refuses_another_models_scores(self):
        for sha in ("ffff", ""):
            with self.assertRaises(SystemExit):
                extra_human_logits(self.X, sha, self.NEW[:1])


class TestStayClose(unittest.TestCase):
    def test_layer_rates_fall_toward_the_embeddings(self):
        m = tiny(2)
        g = param_groups(m, 1.0, llrd=0.5)
        self.assertEqual([x["lr"] for x in g], [0.125, 0.25, 0.5, 1.0])
        self.assertEqual(sum(len(x["params"]) for x in g), len(list(m.parameters())))

    def test_frozen_layers_are_not_trained(self):
        m = tiny(2)
        g = param_groups(m, 1.0, freeze_layers=1)
        self.assertEqual(len(g), 2)
        frozen = [n for n, p in m.named_parameters() if not p.requires_grad]
        self.assertTrue(frozen and all("embeddings" in n or ".layers.0." in n for n in frozen))

    def test_pull_moves_weights_toward_the_start(self):
        p = torch.nn.Parameter(torch.tensor([2.0]))
        opt = torch.optim.AdamW([p], lr=0.1)
        pull_to_start(opt, {p: torch.tensor([0.0])}, 5.0)
        torch.testing.assert_close(p.data, torch.tensor([1.0]))


class TestNoise(unittest.TestCase):
    def test_edits_are_light_and_reproducible(self):
        t = " ".join(f"sentence{i} contains several ordinary words" for i in range(40))
        got = [add_noise(t, np.random.default_rng(s)) for s in range(20)]
        self.assertEqual(got[3], add_noise(t, np.random.default_rng(3)))
        for g in got:
            self.assertNotEqual(g, t)
            self.assertLess(abs(len(g.split()) - 200), 35)
            self.assertGreater(len(set(g.split()) & set(t.split())) / len(set(t.split())), 0.75)


if __name__ == "__main__":
    unittest.main()
