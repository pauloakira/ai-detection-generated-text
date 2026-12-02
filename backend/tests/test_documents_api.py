"""POST /documents/analyze — SSE contract, errors, auth. Uses fake detectors."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_document_service
from app.application.document_service import DocumentAnalysisService
from app.domain.calibration import Calibration
from app.domain.windowing import approx_tokens
from app.infrastructure.ingestion import DocumentExtractor
from app.main import app
from tests.doc_factory import make_docx, make_pdf
from tests.fakes import FakeCheap, FakeExpensive


class FakeProvider:
    def __init__(self) -> None:
        self.exp = FakeExpensive()

    def cheap_detectors(self):
        return [FakeCheap()]

    def expensive_ready(self):
        return [self.exp]

    def calibration(self) -> Calibration:
        return Calibration.default()

    def count_tokens(self, text: str) -> int:
        return approx_tokens(text)

    def tier(self) -> str:
        return "standard"


@pytest.fixture()
def client():
    provider = FakeProvider()
    service = DocumentAnalysisService(DocumentExtractor(), provider, batch_size=4)
    app.dependency_overrides[get_document_service] = lambda: service
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def parse_sse(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_full_scan_streams_document_windows_and_report(client: TestClient) -> None:
    r = client.post("/documents/analyze", files={"file": ("thesis.docx", make_docx())},
                    data={"mode": "full"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    kinds = [k for k, _ in events]
    assert kinds[0] == "document" and kinds[-1] == "report"
    doc = events[0][1]
    assert [c["title"] for c in doc["chapters"]] == ["1 Introduction", "2 Methods", "3 Results"]
    windows = [d for k, d in events if k == "window"]
    assert len(windows) == doc["n_windows"] > 0
    for w in windows:
        assert doc["text"][w["start"]:w["end"]]  # spans index into the streamed text
        assert w["band"] in ("likely_ai", "uncertain", "likely_human")
    report = events[-1][1]
    assert report["strategy"] == "full_scan"
    assert report["calibration_version"] == "uncalibrated"
    assert report["ai_share"]["margin"] is None
    assert len(report["chapters"]) == 3
    assert "not proof" in report["disclaimer"]
    assert any(k == "progress" for k in kinds)


def test_quick_estimate_streams_estimates(client: TestClient) -> None:
    r = client.post("/documents/analyze", files={"file": ("thesis.pdf", make_pdf())},
                    data={"mode": "quick", "target_margin": "0.2"})
    assert r.status_code == 200
    events = parse_sse(r.text)
    assert any(k == "estimate" for k, _ in events)
    report = events[-1][1]
    assert report["strategy"] == "sampled_estimate"
    assert report["ai_share"]["low"] is not None and report["ai_share"]["high"] is not None
    assert report["stop_reason"] in ("target_margin", "exhausted", "sprt_all_ai",
                                     "sprt_all_human", "max_fraction")


def test_large_text_beyond_the_100k_cap_is_accepted(client: TestClient) -> None:
    para = "This sentence is part of a very long thesis chapter about archives. " * 30
    body = "\n\n".join(f"CHAPTER {i}\n\n" + "\n\n".join([para] * 8) for i in range(1, 9))
    assert len(body) > 100_000
    r = client.post("/documents/analyze", files={"file": ("long.txt", body.encode())},
                    data={"mode": "quick"})
    assert r.status_code == 200
    assert parse_sse(r.text)[-1][0] == "report"


@pytest.mark.parametrize(
    ("files", "data", "status", "code"),
    [
        ({"file": ("a.exe", b"MZ")}, {}, 415, "unsupported_format"),
        ({"file": ("a.pdf", b"not a pdf")}, {}, 415, "unsupported_format"),
        ({"file": ("a.txt", b"")}, {}, 422, "empty_file"),
        ({"file": ("a.txt", b"Hi.")}, {"mode": "both"}, 422, "bad_mode"),
        ({"file": ("a.md", b"# References\n\nSmith (2020).")}, {}, 422, "no_prose"),
    ],
)
def test_errors_are_json_before_streaming(client, files, data, status, code) -> None:
    r = client.post("/documents/analyze", files=files, data=data)
    assert r.status_code == status
    assert r.json()["error"]["code"] == code


def test_bearer_token_is_enforced(client: TestClient, monkeypatch) -> None:
    monkeypatch.setenv("APP_TOKEN", "s3cret")
    files = {"file": ("a.txt", b"Some prose to analyse here, long enough.")}
    assert client.post("/documents/analyze", files=files).status_code == 401
    ok = client.post("/documents/analyze", files=files,
                     headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200


def test_cors_preflight_from_dev_origin(client: TestClient) -> None:
    r = client.options("/documents/analyze", headers={
        "Origin": "http://localhost:1420", "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:1420"


def test_models_status_reports_tier_and_calibration(client: TestClient) -> None:
    body = client.get("/models/status").json()
    assert body["tier"] in ("lite", "standard")
    assert body["calibration"]["version"] == "uncalibrated"
    assert {m["name"] for m in body["models"]} >= {"heuristic_baseline", "lm_features_gpt2"}
