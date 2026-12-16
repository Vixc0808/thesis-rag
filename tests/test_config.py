from app.core import config


def test_relative_data_dir_resolves_against_root(monkeypatch):
    monkeypatch.delenv("KB_UPLOAD_DIR", raising=False)
    monkeypatch.delenv("KB_CHROMA_DIR", raising=False)
    monkeypatch.setenv("KB_DATA_DIR", "data-relative")

    settings = config.get_settings()

    assert settings.data_dir == config.ROOT / "data-relative"
    assert settings.data_dir.is_absolute()
    assert settings.upload_dir == config.ROOT / "data-relative" / "uploads"
    assert settings.chroma_dir == config.ROOT / "data-relative" / "chroma"


def test_absolute_data_dir_is_kept(monkeypatch, tmp_path):
    monkeypatch.setenv("KB_DATA_DIR", str(tmp_path))

    settings = config.get_settings()

    assert settings.data_dir == tmp_path


def test_default_temperature_matches_experiment_protocol(monkeypatch):
    monkeypatch.delenv("KB_TEMPERATURE", raising=False)
    assert config.get_settings().temperature == 0.0
