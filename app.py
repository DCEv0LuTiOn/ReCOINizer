"""Webanwendung: Bild hochladen, Münzen erkennen, Ergebnis als HTML-Seite anzeigen."""
import csv
import io
import json
import re
import secrets
from pathlib import Path

from flask import Flask, Response, abort, jsonify, render_template, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError

import config
from yolo import Muenzerkenner, format_euro

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024
app.jinja_env.filters["euro"] = format_euro
erkenner = Muenzerkenner()


def fehlerseite(text, status=400):
    return render_template("index.html", fehler=text), status


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html")

    datei = request.files.get("bild")
    if not datei or not datei.filename:
        return fehlerseite("Bitte zuerst ein Bild auswählen.")
    endung = Path(datei.filename).suffix.lower()
    if endung not in config.ERLAUBTE_ENDUNGEN:
        return fehlerseite("Nur JPG- und PNG-Dateien werden unterstützt.")

    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    name = secrets.token_hex(8)
    upload = config.UPLOAD_DIR / f"{name}{endung}"
    datei.save(upload)
    try:
        with Image.open(upload) as bild:
            bild.verify()
    except (UnidentifiedImageError, OSError):
        upload.unlink(missing_ok=True)
        return fehlerseite("Die Datei ist kein gültiges Bild.")

    try:
        ergebnis = erkenner.erkenne(upload, config.RESULT_DIR / f"{name}.jpg")
    except FileNotFoundError as fehler:
        return fehlerseite(str(fehler), 503)
    (config.RESULT_DIR / f"{name}.json").write_text(
        json.dumps(ergebnis, ensure_ascii=False), encoding="utf-8")
    return render_template("index.html", ergebnis=ergebnis, bild=f"{name}.jpg", name=name,
                           schwelle=round(100 * erkenner.conf), dateiname=datei.filename)


@app.route("/ergebnisse/<path:dateiname>")
def ergebnisbild(dateiname):
    return send_from_directory(config.RESULT_DIR, dateiname)


@app.route("/export/<name>.csv")
def export_csv(name):
    datei = config.RESULT_DIR / f"{name}.json"
    if not re.fullmatch(r"[0-9a-f]{16}", name) or not datei.exists():
        abort(404)
    erg = json.loads(datei.read_text(encoding="utf-8"))
    ausgabe = io.StringIO()
    schreiber = csv.writer(ausgabe, delimiter=";")
    schreiber.writerow(["Münzart", "Anzahl", "Einzelwert", "Summe"])
    for p in erg["positionen"]:
        schreiber.writerow([p["bezeichnung"], p["anzahl"],
                            format_euro(p["einzelwert_cent"]), format_euro(p["summe_cent"])])
    schreiber.writerow(["Gesamt", erg["gesamt_anzahl"], "", format_euro(erg["gesamt_cent"])])
    return Response("﻿" + ausgabe.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=muenzen_{name}.csv"})


@app.route("/live")
def live():
    return render_template("live.html", max_breite=config.LIVE_MAX_BREITE,
                           schwelle=round(100 * erkenner.conf))


@app.route("/api/frame", methods=["POST"])
def api_frame():
    """Nimmt ein einzelnes Kamerabild (JPEG) entgegen und liefert die Erkennung als JSON.

    Es wird nichts gespeichert. Die Schwelle kommt als ?conf=0.5 (0 bis 1).
    """
    daten = request.get_data(cache=False)
    if not daten or len(daten) > config.LIVE_MAX_KB * 1024:
        return jsonify(fehler="Bild fehlt oder ist zu groß."), 400
    try:
        schwelle = float(request.args.get("conf", erkenner.conf))
    except ValueError:
        return jsonify(fehler="Ungültige Schwelle."), 400
    if not 0.0 <= schwelle <= 1.0:
        return jsonify(fehler="Die Schwelle muss zwischen 0 und 1 liegen."), 400
    schwelle = min(max(schwelle, 0.05), 0.95)
    try:
        with Image.open(io.BytesIO(daten)) as roh:
            bild = ImageOps.exif_transpose(roh).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return jsonify(fehler="Das Kamerabild ist kein gültiges Bild."), 400
    try:
        ergebnis = erkenner.erkenne_bild(bild, schwelle)
    except FileNotFoundError as fehler:
        return jsonify(fehler=str(fehler)), 503
    antwort = jsonify(ergebnis)
    antwort.headers["Cache-Control"] = "no-store"
    return antwort


@app.errorhandler(413)
def zu_gross(_):
    return fehlerseite(f"Das Bild ist größer als {config.MAX_UPLOAD_MB} MB.", 413)
