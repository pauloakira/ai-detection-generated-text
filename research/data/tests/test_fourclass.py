"""Four-class head, score and contrastive loss (docs section 16)."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pipeline.finetune import ai_logit, multi_class_head, supcon_loss  # noqa: E402
from pipeline.textnorm import normalise, repair_glue  # noqa: E402


def fake(n_labels: int):
    torch.manual_seed(0)
    return SimpleNamespace(classifier=torch.nn.Linear(8, n_labels),
                           config=SimpleNamespace(num_labels=n_labels), num_labels=n_labels)


@pytest.mark.parametrize("start", [1, 2])
def test_four_class_head_keeps_the_starting_score(start):
    m = fake(start)
    x = torch.randn(5, 8)
    before = m.classifier(x)
    before = before[:, 0] if start == 1 else before[:, 1] - before[:, 0]
    m4 = multi_class_head(m, 4)
    assert m4.classifier.out_features == 4 and m4.config.num_labels == 4
    assert torch.allclose(ai_logit(m4.classifier(x)), before, atol=1e-5)
    p = m4.classifier(x).softmax(1)
    assert torch.allclose(p[:, 2:].sum(1), torch.sigmoid(before), atol=1e-5)


def test_ai_logit_is_the_binary_logit_for_two_classes():
    lg = torch.tensor([[0.3, 1.2], [2.0, -1.0]])
    assert torch.allclose(ai_logit(lg), lg[:, 1] - lg[:, 0])


def test_supcon_prefers_clustered_classes():
    y = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    good = torch.eye(4).repeat_interleave(2, 0) + 0.01 * torch.randn(8, 4)
    bad = torch.randn(8, 4)
    assert supcon_loss(good, y) < supcon_loss(bad, y)
    assert np.isfinite(float(supcon_loss(torch.randn(3, 4), torch.tensor([0, 1, 2]))))


def test_normaliser_v2_only_adds_spaces():
    t = "We measured\u200b the cells.The results  were clear!Next we tested U.S.A. data."
    v1, v2 = normalise(t), repair_glue(normalise(t))
    assert v2 == "We measured the cells. The results were clear! Next we tested U.S.A. data."
    assert v2.replace(" ", "") == v1.replace(" ", "")
    assert repair_glue(v2) == v2
