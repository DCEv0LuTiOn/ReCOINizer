import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from download_dataset import ersetze_datensatz, pruefe_version


def test_pruefe_version_akzeptiert_tatsaechliche_version():
    pruefe_version({"roboflow": {"version": 3}}, 3)


def test_pruefe_version_meldet_veralteten_datensatz():
    with pytest.raises(SystemExit, match="Version 3 angefordert.*Version 1"):
        pruefe_version({"roboflow": {"version": 1}}, 3)


def test_pruefe_version_meldet_fehlende_metadaten():
    with pytest.raises(SystemExit, match="keine gueltige Roboflow-Versionsnummer"):
        pruefe_version({}, 3)


def test_ersetze_datensatz_entfernt_alte_dateien(tmp_path):
    ziel = tmp_path / "dataset"
    ziel.mkdir()
    (ziel / "alt.txt").write_text("alt", encoding="utf-8")

    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "neu.txt").write_text("neu", encoding="utf-8")

    ersetze_datensatz(staging, ziel)

    assert not (ziel / "alt.txt").exists()
    assert (ziel / "neu.txt").read_text(encoding="utf-8") == "neu"
