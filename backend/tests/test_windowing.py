from app.domain.document import Chapter, Document, WindowConfig
from app.domain.windowing import make_windows


def _doc(chapter_words: list[int]) -> Document:
    parts, chapters, pos = [], [], 0
    for ci, n in enumerate(chapter_words):
        body = " ".join(f"w{ci}_{i}" for i in range(n))
        if parts:
            parts.append("\n\n")
            pos += 2
        chapters.append(Chapter(ci, f"Ch {ci}", pos, pos + len(body)))
        parts.append(body)
        pos += len(body)
    return Document(name="d", text="".join(parts), chapters=tuple(chapters))


def _words(w) -> list[str]:
    return w.text.split()


def test_windows_have_size_overlap_and_cover_everything() -> None:
    doc = _doc([1000])
    ws = make_windows(doc, WindowConfig(words=400, overlap=50), count_tokens=lambda t: 1)
    assert [w.word_count for w in ws] == [400, 400, 400]
    assert _words(ws[0])[-50:] == _words(ws[1])[:50]  # 50-word overlap
    assert _words(ws[-1])[-1] == "w0_999"  # last window anchored to the end
    covered = set()
    for w in ws:
        covered.update(_words(w))
    assert len(covered) == 1000
    for w in ws:
        assert doc.text[w.start:w.end] == w.text


def test_window_text_is_single_space_joined_words() -> None:
    doc = Document(name="d", text="one two\n\nthree  four", chapters=(
        Chapter(0, "c", 0, 20),))
    (w,) = make_windows(doc, WindowConfig(), count_tokens=lambda t: 1)
    assert w.text == "one two three four"
    assert (w.start, w.end) == (0, 20)


def test_window_starts_match_the_calibration_pipeline() -> None:
    # Reference rule: starts 0, 350, 700, … while start + 400 < n, then n − 400.
    for n, starts in [(401, [0, 1]), (750, [0, 350]), (1000, [0, 350, 600]),
                      (1234, [0, 350, 700, 834])]:
        ws = make_windows(_doc([n]), WindowConfig(), count_tokens=lambda t: 1)
        assert [int(w.text.split()[0].split("_")[1]) for w in ws] == starts, n
        assert all(w.word_count == 400 for w in ws)


def test_windows_never_cross_chapters_and_skip_tiny_ones() -> None:
    doc = _doc([450, 10, 120])
    ws = make_windows(doc, WindowConfig(), count_tokens=lambda t: 1)
    assert [w.chapter_index for w in ws] == [0, 0, 2]
    for w in ws:
        ch = doc.chapters[w.chapter_index]
        assert ch.start <= w.start and w.end <= ch.end
    assert ws[-1].word_count == 120
    assert [w.index for w in ws] == [0, 1, 2]


def test_token_budget_shrinks_windows() -> None:
    doc = _doc([900])
    ws = make_windows(
        doc, WindowConfig(words=400, overlap=50, max_tokens=512),
        count_tokens=lambda t: 2 * len(t.split()),  # 2 tokens/word → ≤ 256 words
    )
    assert all(2 * w.word_count <= 512 for w in ws)
    covered = set()
    for w in ws:
        covered.update(_words(w))
    assert len(covered) == 900  # still full coverage


def test_single_short_document_still_gets_a_window() -> None:
    ws = make_windows(_doc([12]), WindowConfig(), count_tokens=lambda t: 1)
    assert len(ws) == 1 and ws[0].word_count == 12
