"""Lädt den gelabelten Datensatz aus Roboflow im YOLO-Format herunter."""
import os
import shutil
import sys
import tempfile
from pathlib import Path

import yaml
from dotenv import load_dotenv
from roboflow import Roboflow

import config


def hole_einstellung(name):
    wert = os.environ.get(name)
    if not wert:
        sys.exit(f"{name} fehlt. Bitte in der Datei .env eintragen (Vorlage: .env.example).")
    return wert


def data_yaml_reparieren(ordner, dataset_pfad=None):
    """Setzt absolute Pfade in der data.yaml, damit Ultralytics den Datensatz sicher findet."""
    datei = ordner / "data.yaml"
    inhalt = yaml.safe_load(datei.read_text(encoding="utf-8"))
    inhalt["path"] = str((dataset_pfad or ordner).resolve())
    inhalt["train"] = "train/images"
    inhalt["val"] = "valid/images"
    if (ordner / "test" / "images").exists():
        inhalt["test"] = "test/images"
    datei.write_text(yaml.safe_dump(inhalt, allow_unicode=True), encoding="utf-8")
    return inhalt


def pruefe_version(inhalt, erwartet):
    try:
        geladen = int(inhalt["roboflow"]["version"])
    except (KeyError, TypeError, ValueError):
        raise SystemExit("Die data.yaml enthaelt keine gueltige Roboflow-Versionsnummer.")
    if geladen != erwartet:
        raise SystemExit(
            f"Version {erwartet} angefordert, aber data.yaml beschreibt Version {geladen}. "
            "Der lokale Datensatz wurde nicht korrekt aktualisiert."
        )


def ersetze_datensatz(staging, ziel):
    backup = staging.parent / "altes-dataset"
    if ziel.exists():
        ziel.replace(backup)
    try:
        staging.replace(ziel)
    except OSError:
        if backup.exists():
            backup.replace(ziel)
        raise
    if backup.exists():
        shutil.rmtree(backup)


def main():
    load_dotenv()
    rf = Roboflow(api_key=hole_einstellung("ROBOFLOW_API_KEY"))
    projekt = rf.workspace(hole_einstellung("ROBOFLOW_WORKSPACE")).project(
        hole_einstellung("ROBOFLOW_PROJECT")
    )
    version = int(hole_einstellung("ROBOFLOW_VERSION"))
    config.DATASET_DIR.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="roboflow-download-", dir=config.DATASET_DIR.parent
    ) as temporaer:
        temporaer = Path(temporaer)
        staging = temporaer / "dataset"
        staging.mkdir()
        projekt.version(version).download("yolov8", location=str(staging), overwrite=True)

        inhalt = data_yaml_reparieren(staging, config.DATASET_DIR)
        pruefe_version(inhalt, version)
        ersetze_datensatz(staging, config.DATASET_DIR)

    print(f"Datensatz (Version {inhalt['roboflow']['version']}) liegt in: {config.DATASET_DIR}")
    print(f"Klassen ({len(inhalt['names'])}): {inhalt['names']}")
    for split in ("train", "valid", "test"):
        bildordner = config.DATASET_DIR / split / "images"
        anzahl = sum(1 for datei in bildordner.iterdir() if datei.is_file()) if bildordner.is_dir() else 0
        print(f"Bilder {split}: {anzahl}")


if __name__ == "__main__":
    main()
