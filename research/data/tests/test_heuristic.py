import sys
import unittest
from pathlib import Path

from pipeline.heuristic import heuristic

BACKEND = Path(__file__).resolve().parents[3] / "backend"


class TestHeuristicParity(unittest.TestCase):
    TEXTS = [
        "Short text.",
        "The model was trained on a large corpus. It performs well. Results are shown below! "
        "We also discuss limitations? Further work is planned in the next section of the paper.",
        " ".join(["This is a sentence with some words in it."] * 12),
        "One. Two words here. Three words are here now. " * 10,
    ]

    def test_matches_backend(self):
        if not (BACKEND / "app").exists():
            self.skipTest("backend not in this checkout")
        sys.path.insert(0, str(BACKEND))
        try:
            from app.infrastructure.detectors.heuristic import HeuristicDetector
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"backend not importable: {e}")
        finally:
            sys.path.remove(str(BACKEND))
        d = HeuristicDetector()
        for t in self.TEXTS:
            s = d.analyze(t)
            self.assertEqual(heuristic(t), (s.score, s.weight), t[:40])


if __name__ == "__main__":
    unittest.main()
