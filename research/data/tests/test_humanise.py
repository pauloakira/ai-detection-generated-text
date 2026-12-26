"""Humanised-text stage 0: prompts, plan balance and the go / stop rule (docs 17.11-17.17)."""
import unittest

from pipeline import humanise as H


class Humanise(unittest.TestCase):
    def test_prompts_are_ours_and_split(self):
        self.assertEqual(set(H.HUMANISE), set(H.TRAIN_PROMPTS) | set(H.HELD_OUT_PROMPTS))
        self.assertFalse(set(H.TRAIN_PROMPTS) & set(H.HELD_OUT_PROMPTS))
        msg, i, t = H.message("hum_ai", "x1", "T", "A", "SRC TEXT", "H5")
        self.assertTrue(msg.endswith("Output only the abstract.\n\nSRC TEXT"))
        self.assertEqual(i, "H5")
        self.assertIn(t, (0.7, 1.0))
        # both sides of a paper share prompt and temperature
        self.assertEqual(H.message("hum_human", "x1", "T", "A", "S", "H5")[2], t)
        self.assertIn("physics researcher", H.message("hum_ai", "x", "T", "A", "S", "H3", "physics")[0])

    def test_writer_and_humaniser_pairs_are_balanced(self):
        w, h = H.WRITERS, H.HUMANISERS          # as planned; the probe may drop some (17.18)
        pairs = {(w[p % 4], h[(p + p // 4) % 4]) for p in range(16)}
        self.assertEqual(len(pairs), 16)
        self.assertEqual(h[:2], ["claude-sonnet-5.6", "gpt-5.4"])
        self.assertFalse(set(h[2:]) & H.SEEN)

    def test_go_rule(self):
        self.assertTrue(H.go(0.15, 0.01))
        self.assertFalse(H.go(0.149, 0.05))
        self.assertFalse(H.go(0.30, 0.0))


if __name__ == "__main__":
    unittest.main()
