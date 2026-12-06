from app.infrastructure.preprocessing.normalizer import normalize, normalize_with_map


def test_nfkc_folds_fullwidth_ligatures_and_math_letters() -> None:
    assert normalize("ｆｕｌｌ ﬁne 𝐛𝐨𝐥𝐝") == "full fine bold"


def test_zero_width_and_soft_hyphen_are_removed() -> None:
    assert normalize("in\u200bvis\u200dible\u00adtext\ufeff") == "invisibletext"


def test_odd_whitespace_becomes_single_space() -> None:
    assert normalize("a\u00a0b\u2003\u2003c\td") == "a b c d"


def test_newlines_are_normalised_and_capped() -> None:
    assert normalize("a\r\nb\rc\n\n\n\nd  \n e") == "a\nb\nc\n\nd\ne"


def test_typographic_punctuation_is_kept_like_the_calibration_pipeline() -> None:
    # research/data/pipeline/textnorm.py does not fold quotes/dashes; neither do we.
    s = "\u201cIt\u2019s\u201d \u2014 done\u2026"
    assert normalize(s) == "\u201cIt\u2019s\u201d \u2014 done..."  # NFKC: … → ...


def test_homoglyphs_folded_inside_latin_words() -> None:
    # Cyrillic а/о and Greek ο hidden inside English words.
    assert normalize("tеxt wіth hοmоglyphs") == "text with homoglyphs"


def test_genuine_cyrillic_and_greek_words_are_kept() -> None:
    assert normalize("привет мир") == "привет мир"
    assert normalize("λόγος") == "λόγος"


def test_offset_map_points_back_to_source() -> None:
    src = "A\u200b\u00a0\u00a0b\ufb01c"
    out, mp = normalize_with_map(src)
    assert out == "A bfic"
    assert len(mp) == len(out) + 1 and mp[-1] == len(src)
    assert src[mp[out.index("b")]] == "b"
    assert src[mp[out.index("f")]] == "\ufb01"  # both letters of the ligature map back
    assert mp == sorted(mp)


def test_combining_marks_compose() -> None:
    assert normalize("café") == "café"


def test_homoglyph_words_made_only_of_lookalikes_are_folded() -> None:
    # A word made only of look-alikes folds; "Привет" has letters outside the table.
    assert normalize("\u0441\u043e\u0440") == "cop"
    assert normalize("Привет") == "Привет"
