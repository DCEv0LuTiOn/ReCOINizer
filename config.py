"""Zentrale Einstellungen für ReCOINizer."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Daten und Modelle
DATASET_DIR = BASE_DIR / "data" / "dataset"
DATA_YAML = DATASET_DIR / "data.yaml"
MODEL_PATH = BASE_DIR / "models" / "best.pt"
RUNS_DIR = BASE_DIR / "runs"

# Webanwendung
UPLOAD_DIR = BASE_DIR / "uploads"
RESULT_DIR = BASE_DIR / "ergebnisse"
ERLAUBTE_ENDUNGEN = {".jpg", ".jpeg", ".png"}
MAX_UPLOAD_MB = 16

# Training und Erkennung
BASIS_MODELL = "yolo26n.pt"   # Vortrainiertes Modell (wird automatisch geladen)
MIN_SICHERHEIT = 0.5          # ab dieser Sicherheit wird eine Münze gezählt
UNSICHER_AB = 0.25            # Treffer zwischen diesem Wert und MIN_SICHERHEIT werden als "unsicher" angezeigt
AGNOSTIC_NMS = True           # überlappende Boxen verschiedener Klassen zusammenfassen (verhindert Doppelzählung einer Münze)

# Live-Kamera
LIVE_MAX_BREITE = 640         # Bilder werden im Browser auf diese Breite verkleinert (schneller, passt zu YOLO imgsz 640)
LIVE_MAX_KB = 1024            # größere Einzelbilder lehnt der Server ab

# Server (für andere Rechner im Netz: RECOINIZER_HOST=0.0.0.0 setzen)
HOST = os.environ.get("RECOINIZER_HOST", "127.0.0.1")
PORT = int(os.environ.get("RECOINIZER_PORT", "5000"))
