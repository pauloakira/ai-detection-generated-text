from pathlib import Path

from app.infrastructure.models_repo import ModelRepository
from app.infrastructure.settings import Settings, default_models_dir


def test_models_dir_env_with_spaces(monkeypatch, tmp_path: Path) -> None:
    d = tmp_path / "External SSD" / "_ai_data"
    monkeypatch.setenv("MODELS_DIR", str(d))
    monkeypatch.setenv("LOAD_MODELS", "0")
    s = Settings.from_env()
    assert s.models_dir == d and s.load_models is False


def test_default_models_dir_is_app_data(monkeypatch) -> None:
    monkeypatch.delenv("MODELS_DIR", raising=False)
    assert Settings.from_env().models_dir == default_models_dir()
    assert "aitextdetector" in str(default_models_dir())


def test_hf_snapshot_resolution(tmp_path: Path) -> None:
    root = tmp_path / "hf_cache" / "hub" / "models--openai-community--gpt2"
    (root / "snapshots" / "abc123").mkdir(parents=True)
    (root / "refs").mkdir()
    (root / "refs" / "main").write_text("abc123\n")
    repo = ModelRepository(models_dir=tmp_path, artifacts_dir=tmp_path)
    assert repo.available
    assert repo.hf_snapshot("openai-community/gpt2") == root / "snapshots" / "abc123"
    assert repo.hf_snapshot("missing/model") is None


def test_missing_models_dir_is_reported(tmp_path: Path) -> None:
    repo = ModelRepository(models_dir=tmp_path / "unplugged", artifacts_dir=tmp_path)
    assert not repo.available
    assert repo.hf_snapshot("openai-community/gpt2") is None
    assert repo.calibration_file() is None
