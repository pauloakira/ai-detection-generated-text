"""Fake detectors and documents for strategy/API tests (no ML imports)."""

from __future__ import annotations

from collections.abc import Sequence

from app.domain.document import Chapter, Document
from app.domain.models import ModelInfo, Signal

AI_WORD = "zzai"


class FakeCheap:
    """Cheap screen: unsure (0.5) on every window unless told otherwise."""

    def __init__(self, score_for_ai: float = 0.5, score_for_human: float = 0.5) -> None:
        self.ai, self.human = score_for_ai, score_for_human
        self.calls = 0

    def analyze(self, text: str) -> Signal:
        self.calls += 1
        return Signal("fake_cheap", "0", self.ai if AI_WORD in text else self.human, weight=1.0)

    def info(self) -> ModelInfo:
        return ModelInfo("fake_cheap", "0", "fake")


class FakeExpensive:
    """Perfect expensive detector: 0.95 on AI windows, 0.05 otherwise."""

    def __init__(self, name: str = "fake_exp") -> None:
        self.name = name
        self.batches: list[int] = []
        self.seen = 0

    def analyze(self, text: str) -> Signal:
        return self.analyze_batch([text])[0]

    def analyze_batch(self, texts: Sequence[str]) -> list[Signal]:
        self.batches.append(len(texts))
        self.seen += len(texts)
        return [Signal(self.name, "0", 0.95 if AI_WORD in t else 0.05) for t in texts]

    def ready(self) -> bool:
        return True

    def info(self) -> ModelInfo:
        return ModelInfo(self.name, "0", "fake", cost="expensive")


def make_doc(chapters: Sequence[tuple[int, int]], words_per_window: int = 20) -> Document:
    """chapters = [(n_human_windows, n_ai_windows), ...]; windows don't overlap when
    used with WindowConfig(words=20, overlap=0)."""
    parts: list[str] = []
    chs: list[Chapter] = []
    pos = 0
    counter = 0
    for ci, (h, a) in enumerate(chapters):
        blocks = []
        for kind in ["h"] * h + ["a"] * a:
            words = ["word" + chr(97 + counter % 26) + chr(97 + k % 26)
                     for k in range(words_per_window)]
            if kind == "a":
                words[0] = AI_WORD
            counter += 1
            blocks.append(" ".join(words))
        body = " ".join(blocks)
        if parts:
            parts.append("\n\n")
            pos += 2
        chs.append(Chapter(ci, f"Chapter {ci + 1}", pos, pos + len(body)))
        parts.append(body)
        pos += len(body)
    return Document(name="fake.txt", text="".join(parts), chapters=tuple(chs))
