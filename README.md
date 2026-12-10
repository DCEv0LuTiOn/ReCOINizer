# ReCOINizer
KI-Münzerkennung: Münzen auf einem Foto erkennen, zählen und den Gesamtwert berechnen.

## Einrichtung (Windows, PowerShell)
```powershell
uv sync --extra intel     # Intel Arc
# oder: uv sync --extra nvidia
copy .env.example .env      # danach Roboflow-Zugangsdaten in .env eintragen
```

## Ablauf
```powershell
uv run --extra intel download_dataset.py  # Intel Arc; für NVIDIA "nvidia" statt "intel"
uv run --extra intel train.py             # Gerät wird automatisch erkannt
uv run --extra intel evaluate.py
uv run --extra intel main.py
uv run --extra intel pytest
```

`train.py` bevorzugt automatisch NVIDIA CUDA, danach Intel XPU und fällt andernfalls
auf CPU zurück. Das passende Extra muss bei `uv sync` und `uv run` angegeben werden:
`intel` installiert PyTorch mit XPU-Unterstützung, `nvidia` die CUDA-Variante.
Die Extras sind gegenseitig ausschließend. Für eine manuelle Geräteauswahl kann
zum Beispiel `uv run --extra intel train.py --device xpu:0` verwendet werden.

## Dateien
| Datei | Zweck |
|-------|-------|
| `config.py` | Pfade und Einstellungen |
| `download_dataset.py` | Roboflow-Datensatz laden und `data.yaml` reparieren |
| `train.py` | Training des YOLO-Modells |
| `evaluate.py` | Kennzahlen und Konfusionsmatrix |
| `yolo.py` | Erkennung, Zählung, Wertberechnung |
| `app.py`, `templates/index.html` | Upload (JPG/PNG) und HTML-Ausgabe |

Die Klassennamen in Roboflow müssen den Nennwert enthalten, z. B. `1cent`, `50cent`, `2euro`
(auch `2 Euro` oder `50_ct` werden erkannt).
