import unittest

import numpy as np

from pipeline import step2 as S
from pipeline.step2_modal import edit_char, edit_word

H = "We study bees. They fly far. We count them in fields. The result is clear."
A = "This paper studies bees. It finds that they fly. It counts them. It concludes well."


class Step2(unittest.TestCase):
    def test_both_polishes_of_a_paper_share_prompt_and_temperature(self):
        for i in range(50):
            h, a = (S.message(k, str(i), "t", H, s) for k, s in
                    (("polish_human", H), ("polish_ai", A)))
            assert h[1:] == a[1:] and H in h[0] and A in a[0]

    def test_detectrl_prompt_for_about_half(self):
        n = np.mean([S.message("polish_human", str(i), "t", H, H)[1] == 0 for i in range(2000)])
        assert 0.45 < n < 0.55

    def test_clean_removes_chat_wrapping_only(self):
        assert S.clean(f"Here is the polished abstract:\n\n**Abstract:** {H}\n\nNote: I fixed it.") == H
        assert S.clean(H) == H
        assert S.clean(f"Abstract: {H}") == H
        assert S.clean(f"Title: Bees in Northern Fields\n\nAbstract: {H}") == H

    def test_mix_swaps_a_quarter(self):
        m = S.sentences(S.mix_human(A, H, np.random.default_rng(1)))
        assert len(m) == 4 and sum(s in S.sentences(H) for s in m) == 1

    def test_edits_change_some_words(self):
        t = " ".join([H] * 10)
        c = edit_char(t, np.random.default_rng(1))
        w = edit_word(t, np.random.default_rng(1), lambda x: ["xx"] if x == "bees" else [])
        assert c != t and "xx" in w and "far" in w

    def test_pass_rule(self):
        live = {"polished@1": .067, "edited_ai@1": .464}
        R = {"A": live, "a": {"polished@1": .050, "edited_ai@1": .495},
             "b": {"polished@1": .051, "edited_ai@1": .70}, "c": {"polished@1": .01, "edited_ai@1": .48},
             "d": {"polished@1": .03, "edited_ai@1": .52}}
        assert S.pick(R) == "d"
        assert S.pick({"A": live, "b": R["b"], "c": R["c"]}) is None



def _r(pol, edited, ci_lo, raw, auroc=0.98, tpr=0.85, f1=0.004, f5=0.036):
    return {"polished@1": pol, "edited_ai@1": edited, "edited_gain_ci": [ci_lo, 0.2],
            "kinds@1": {"direct_prompt": raw},
            "raid": {"auroc": auroc, "tpr1": tpr, "fpr1": f1, "fpr5": f5}}


def _blend_checks_need_every_rule():
    from pipeline.step2 import blend_checks, blend_pick

    live = _r(0.067, 0.464, 0.0, 0.823)
    good = _r(0.04, 0.53, 0.01, 0.80)
    assert all(blend_checks(good, live).values())
    assert not all(blend_checks(_r(0.04, 0.53, 0.01, 0.79), live).values())   # loses 3.3 points
    assert not all(blend_checks(_r(0.051, 0.53, 0.01, 0.80), live).values())  # too many flags
    assert not all(blend_checks(_r(0.04, 0.51, 0.01, 0.80), live).values())   # gain under 5
    assert not all(blend_checks(_r(0.04, 0.53, 0.01, 0.80, f5=0.06), live).values())
    better = _r(0.03, 0.56, 0.02, 0.81)
    R = {"A": live, "PA25": good, "PA50": better}
    for n in R:
        R[n]["checks"] = blend_checks(R[n], live)
    assert blend_pick(R, ["PA25", "PA50"]) == "PA50"
    assert blend_pick({"A": R["A"]}, []) is None


class BlendChecks(unittest.TestCase):
    def test_blend_checks_need_every_rule(self):
        _blend_checks_need_every_rule()


if __name__ == "__main__":
    unittest.main()
