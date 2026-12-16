import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import matrix  # noqa: E402


def test_returns_1_when_no_config_matches(monkeypatch, tmp_path):
    monkeypatch.setattr(matrix, "Embedder", lambda **kwargs: object())

    code = matrix.main(["--only", "__nope__", "--out", str(tmp_path)])

    assert code == 1
    assert not (tmp_path / "m5_matrix.csv").exists()
    assert (tmp_path / "raw").is_dir()
