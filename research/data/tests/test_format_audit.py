import unittest

from pipeline.format_audit import features, verdict


def _features_see_format():
    f = features("A line of text\nwrapped  here — “quoted”")
    assert f["has_newline"] == 1 and f["double_space_per_1k"] > 0
    assert f["em_dash_per_1k"] > 0 and f["curly_quote_per_1k"] > 0
    g = features("plain text")
    assert g["has_newline"] == 0 and g["double_space_per_1k"] == 0


def _r(train_cv, flips, bench_cv):
    return {"train_sets": ["t"], "bench_sets": list(flips),
            "sets": {"t": {"model": {"cv": {"format": train_cv}}},
                     **{b: {"model": {"cv": {"format": bench_cv}}} for b in flips}},
            "transfer": {f"t->{b}": {"format": v} for b, v in flips.items()}}


def _verdict_levels():
    assert verdict(_r(0.80, {"raid": 0.35}, 0.6))["t"]["verdict"] == "problem"
    assert verdict(_r(0.80, {"raid": 0.55}, 0.6))["t"]["verdict"] == "watch"
    assert verdict(_r(0.60, {"raid": 0.30}, 0.6))["t"]["verdict"] == "watch"
    assert verdict(_r(0.60, {"raid": 0.55}, 0.9))["t"]["verdict"] == "watch"
    assert verdict(_r(0.60, {"raid": 0.55}, 0.6))["t"]["verdict"] == "not a problem"
    assert verdict(_r(0.70, {"raid": 0.55}, 0.6))["t"]["verdict"] == "watch"


class FormatAudit(unittest.TestCase):
    def test_features_see_format(self):
        _features_see_format()

    def test_verdict_levels(self):
        _verdict_levels()


if __name__ == "__main__":
    unittest.main()
