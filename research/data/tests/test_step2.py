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


if __name__ == "__main__":
    unittest.main()
