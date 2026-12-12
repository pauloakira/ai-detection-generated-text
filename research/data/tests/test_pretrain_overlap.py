"""Overlap check on synthetic texts (no downloads, no Modal).

    cd research/data && .venv/bin/python -m unittest tests.test_pretrain_overlap -v
"""
import random
import unittest

from pipeline.bench.pretrain_overlap import MIN_COV, MIN_SHARED, Index


class TestIndex(unittest.TestCase):
    def test_finds_cuts_and_longer_texts_but_not_unrelated(self):
        rnd = random.Random(1)
        vocab = [f"w{i}" for i in range(5000)]
        ours = [" ".join(rnd.choices(vocab, k=200)) for _ in range(50)]
        train = [" ".join(ours[7].split()[40:160]).upper(),   # cut, other case
                 " ".join(rnd.choices(vocab, k=200)),         # unrelated
                 ours[3] + " " + ours[9]]                     # longer text with two of ours
        a, t, shared, cov = Index(ours).best(train, {})
        hit = {(int(x), int(y)) for x, y, s, c in zip(a, t, shared, cov)
               if c >= MIN_COV and s >= MIN_SHARED}
        self.assertEqual(hit, {(7, 0), (3, 2), (9, 2)})


if __name__ == "__main__":
    unittest.main()
