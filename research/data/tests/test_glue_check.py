import unittest

import numpy as np

from pipeline.glue_check import add_glue, has_glue, repair


def _repair_only_glued_sentence_joins():
    assert repair("soil.Even so. Fine.") == "soil. Even so. Fine."
    assert repair("e.g. Fig.2 and U.S.A. are kept.") == "e.g. Fig.2 and U.S.A. are kept."
    assert repair("works?Yes") == "works? Yes"
    assert repair("no glue here. None.") == "no glue here. None."
    assert has_glue("cost.The") and not has_glue("cost. The")


def _placebo_glues_one_boundary():
    t = "One sentence here. Another one there. Third one too."
    g = add_glue(t, np.random.default_rng(0))
    assert len(g) == len(t) - 1 and has_glue(g) and repair(g) == t


class GlueCheck(unittest.TestCase):
    def test_repair_only_glued_sentence_joins(self):
        _repair_only_glued_sentence_joins()

    def test_placebo_glues_one_boundary(self):
        _placebo_glues_one_boundary()


if __name__ == "__main__":
    unittest.main()
