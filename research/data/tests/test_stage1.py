import unittest

import pandas as pd

from pipeline import stage1 as S


class Stage1(unittest.TestCase):
    def test_split_is_fixed_and_disjoint(self):
        assert len(S.DEV) == S.N_DEV
        assert {S.part_of(i) for i in range(1, 2801)} == {"dev", "final"}

    def test_seen_texts_are_removed(self):
        import hashlib
        m = [{"id": 1, "llm_type": "x", "title": "t", "abstract": " a b\nc ", "direct_prompt": "d"}]
        sha = hashlib.sha1(b"a bc").hexdigest()[:16]
        assert S.texts_of(m, set()).kind.tolist() == ["abstract", "direct_prompt"]
        assert S.texts_of(m, {sha}).kind.tolist() == ["direct_prompt"]

    def test_only_rewrites_are_dropped(self):
        d = pd.DataFrame({"win_id": ["acad2:rewrite:m:p#0", "acad2:polish:m:p#0", "raid:1#0"]})
        assert S.drop_rewrites(d).win_id.tolist() == ["acad2:polish:m:p#0", "raid:1#0"]

    def test_verdict_rule(self):
        v = lambda c, d: S.verdict(c, d, 0.06)["verdict"]  # noqa: E731
        assert v([0.14, 0.15], [0.08, 0.09]) == "confirmed"
        assert v([0.14, 0.15], [0.14, 0.14]) == "refuted"
        assert v([0.14, 0.15], [0.11, 0.12]) == "inconclusive"
        assert v([0.20, 0.10], [0.08, 0.11]) == "inconclusive"
        assert v([0.08, 0.08], [0.02, 0.02]) == "uninformative"


if __name__ == "__main__":
    unittest.main()
