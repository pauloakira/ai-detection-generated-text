"""Four-class head, score and contrastive loss (docs section 16)."""
import unittest
from types import SimpleNamespace

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from pipeline.textnorm import normalise, repair_glue


def fake(n_labels: int):
    torch.manual_seed(0)
    return SimpleNamespace(classifier=torch.nn.Linear(8, n_labels),
                           config=SimpleNamespace(num_labels=n_labels), num_labels=n_labels)


@unittest.skipIf(torch is None, "torch not installed")
class FourClassHead(unittest.TestCase):
    def test_four_class_head_keeps_the_starting_score(self):
        from pipeline.finetune import ai_logit, multi_class_head

        for start in (1, 2):
            with self.subTest(start=start):
                m = fake(start)
                x = torch.randn(5, 8)
                before = m.classifier(x)
                before = before[:, 0] if start == 1 else before[:, 1] - before[:, 0]
                m4 = multi_class_head(m, 4)
                self.assertEqual(m4.classifier.out_features, 4)
                self.assertEqual(m4.config.num_labels, 4)
                self.assertTrue(torch.allclose(ai_logit(m4.classifier(x)), before, atol=1e-5))
                p = m4.classifier(x).softmax(1)
                self.assertTrue(torch.allclose(p[:, 2:].sum(1), torch.sigmoid(before), atol=1e-5))

    def test_ai_logit_is_the_binary_logit_for_two_classes(self):
        from pipeline.finetune import ai_logit

        lg = torch.tensor([[0.3, 1.2], [2.0, -1.0]])
        self.assertTrue(torch.allclose(ai_logit(lg), lg[:, 1] - lg[:, 0]))

    def test_supcon_prefers_clustered_classes(self):
        from pipeline.finetune import supcon_loss

        y = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
        good = torch.eye(4).repeat_interleave(2, 0) + 0.01 * torch.randn(8, 4)
        bad = torch.randn(8, 4)
        self.assertLess(float(supcon_loss(good, y)), float(supcon_loss(bad, y)))
        self.assertTrue(np.isfinite(float(supcon_loss(torch.randn(3, 4), torch.tensor([0, 1, 2])))))


class NormaliserV2(unittest.TestCase):
    def test_normaliser_v2_only_adds_spaces(self):
        t = "We measured\u200b the cells.The results  were clear!Next we tested U.S.A. data."
        v1, v2 = normalise(t), repair_glue(normalise(t))
        self.assertEqual(v2, "We measured the cells. The results were clear! Next we tested U.S.A. data.")
        self.assertEqual(v2.replace(" ", ""), v1.replace(" ", ""))
        self.assertEqual(repair_glue(v2), v2)


if __name__ == "__main__":
    unittest.main()
