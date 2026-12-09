"""Münzerkennung mit YOLO: erkennen, zählen, Wert berechnen."""
import re
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

import config

_KLASSE = re.compile(r"(\d+)(cent|ct|euro|eur|€)")

WERT_FARBE = {1: "#b45309", 2: "#c2410c", 5: "#a16207", 10: "#0f766e", 20: "#1d4ed8",
              50: "#7e22ce", 100: "#be123c", 200: "#15803d"}
GRAU = "#6b7280"


def wert_in_cent(klassenname):
    """Wandelt einen Klassennamen (z. B. '2cent', '2 Euro', '50_ct') in Cent um.

    Gibt None zurück, wenn der Name nicht erkannt wird.
    """
    name = re.sub(r"[\s_\-.]", "", str(klassenname).lower())
    treffer = _KLASSE.fullmatch(name)
    if not treffer:
        return None
    zahl, einheit = int(treffer.group(1)), treffer.group(2)
    return zahl if einheit in ("cent", "ct") else zahl * 100


def bezeichnung(cent):
    """Anzeigename einer Münze, z. B. '50 Cent' oder '2 Euro'."""
    if cent >= 100 and cent % 100 == 0:
        return f"{cent // 100} Euro"
    return f"{cent} Cent"


def format_euro(cent):
    """Formatiert Cent als deutschen Euro-Betrag, z. B. 740 -> '7,40 €'."""
    euro, rest = divmod(int(cent), 100)
    return f"{euro:,}".replace(",", ".") + f",{rest:02d} €"


def auswerten(klassennamen, sicherheiten=None):
    """Zählt die erkannten Klassen und berechnet Einzel- und Gesamtwerte."""
    klassennamen = list(klassennamen)
    sicher = defaultdict(list)
    if sicherheiten is not None:
        for name, wert in zip(klassennamen, sicherheiten):
            sicher[name].append(wert)
    positionen, unbekannt = [], []
    for name, anzahl in Counter(klassennamen).items():
        cent = wert_in_cent(name)
        if cent is None:
            unbekannt.append(name)
            continue
        werte = sicher.get(name)
        positionen.append({
            "klasse": name,
            "bezeichnung": bezeichnung(cent),
            "anzahl": anzahl,
            "einzelwert_cent": cent,
            "summe_cent": anzahl * cent,
            "sicherheit": round(100 * sum(werte) / len(werte)) if werte else None,
        })
    positionen.sort(key=lambda p: p["einzelwert_cent"], reverse=True)
    return {
        "positionen": positionen,
        "gesamt_anzahl": sum(p["anzahl"] for p in positionen),
        "gesamt_cent": sum(p["summe_cent"] for p in positionen),
        "unbekannt": sorted(unbekannt),
    }


def analysiere(roh, schwelle):
    """Wertet rohe Erkennungen aus.

    roh: Liste von (klasse, sicherheit 0-1, (x1, y1, x2, y2)).
    Erkennungen unter der Schwelle gelten als unsicher und werden nicht gezählt.
    """
    sicher = [r for r in roh if r[1] >= schwelle]
    erg = auswerten([r[0] for r in sicher], [r[1] for r in sicher])
    erkennungen = []
    for nr, (klasse, conf, box) in enumerate(sorted(roh, key=lambda r: (r[2][0], r[2][1])), 1):
        cent = wert_in_cent(klasse)
        if conf < schwelle:
            status = "unsicher"
        elif cent is None:
            status = "nicht gewertet"
        else:
            status = "gewertet"
        erkennungen.append({
            "nr": nr,
            "klasse": klasse,
            "bezeichnung": bezeichnung(cent) if cent is not None else klasse,
            "sicherheit": round(100 * conf),
            "status": status,
            "farbe": WERT_FARBE.get(cent, GRAU),
            "box": [round(v, 1) for v in box],
        })
    erg["erkennungen"] = erkennungen
    erg["unsicher_anzahl"] = len(roh) - len(sicher)
    erg["durchschnitt_sicherheit"] = (
        round(100 * sum(r[1] for r in sicher) / len(sicher)) if sicher else None
    )
    return erg


def _schrift(groesse):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, groesse)
        except OSError:
            continue
    return ImageFont.load_default()


def lade_bild(pfad):
    """Lädt ein Bild so, wie YOLO es sieht (EXIF-Drehung berücksichtigt)."""
    with Image.open(pfad) as roh:
        return ImageOps.exif_transpose(roh).convert("RGB")


def zeichne(bild, erkennungen):
    """Zeichnet nummerierte Boxen: gewertete farbig, unsichere grau und dünn."""
    zeichner = ImageDraw.Draw(bild)
    seite = max(bild.size)
    linie = max(2, round(seite / 400))
    schrift = _schrift(max(14, round(seite / 45)))
    for e in erkennungen:
        x1, y1, x2, y2 = e["box"]
        unsicher = e["status"] == "unsicher"
        farbe = GRAU if unsicher else e["farbe"]
        zeichner.rectangle((x1, y1, x2, y2), outline=farbe, width=1 if unsicher else linie)
        text = f"{e['nr']} {e['bezeichnung']} {e['sicherheit']}%" + (" ?" if unsicher else "")
        l, o, r, u = zeichner.textbbox((0, 0), text, font=schrift)
        breite, hoehe = r - l + 8, u - o + 6
        oben = max(0, y1 - hoehe)
        zeichner.rectangle((x1, oben, x1 + breite, oben + hoehe), fill=farbe)
        zeichner.text((x1 + 4, oben + 3 - o), text, font=schrift, fill="white")
    return bild


class Muenzerkenner:
    """Lädt das trainierte YOLO-Modell beim ersten Einsatz."""

    def __init__(self, modell_pfad=config.MODEL_PATH, conf=config.MIN_SICHERHEIT):
        self.modell_pfad = Path(modell_pfad)
        self.conf = conf
        self._modell = None
        self._sperre = threading.Lock()

    def _lade_modell(self):
        if self._modell is None:
            if not self.modell_pfad.exists():
                raise FileNotFoundError(
                    f"Kein trainiertes Modell gefunden: {self.modell_pfad}. "
                    "Bitte zuerst 'uv run train.py' ausführen."
                )
            from ultralytics import YOLO  # erst hier, damit der Import schnell bleibt
            self._modell = YOLO(str(self.modell_pfad))
        return self._modell

    def erkenne_bild(self, bild, schwelle=None):
        """Erkennt Münzen auf einem PIL-Bild (RGB) und wertet sie aus.

        Wird von der Live-Kamera genutzt. schwelle (0-1) überschreibt die Standard-Sicherheit.
        Der Zugriff auf das Modell ist gesperrt, damit parallele Anfragen sich nicht stören.
        """
        schwelle = self.conf if schwelle is None else schwelle
        with self._sperre:
            modell = self._lade_modell()
            start = time.perf_counter()
            ergebnisse = list(modell.predict(
                bild, conf=min(schwelle, config.UNSICHER_AB),
                agnostic_nms=config.AGNOSTIC_NMS, verbose=False))
            dauer_ms = round((time.perf_counter() - start) * 1000)
            roh = [
                (modell.names[int(box.cls)], float(box.conf),
                 tuple(float(v) for v in box.xyxy[0].tolist()))
                for box in ergebnisse[0].boxes
            ]
        erg = analysiere(roh, schwelle)
        erg["dauer_ms"] = dauer_ms
        erg["bildgroesse"] = list(bild.size)
        return erg

    def erkenne(self, bild_pfad, ausgabe_pfad=None):
        """Erkennt Münzen auf einer Bilddatei und gibt das ausgewertete Ergebnis zurück.

        Mit ausgabe_pfad wird zusätzlich das Bild mit Erkennungsboxen gespeichert.
        """
        bild = lade_bild(bild_pfad)
        erg = self.erkenne_bild(bild)
        if ausgabe_pfad is not None:
            Path(ausgabe_pfad).parent.mkdir(parents=True, exist_ok=True)
            zeichne(bild, erg["erkennungen"]).save(ausgabe_pfad, quality=90)
        return erg


def main():
    import sys
    if len(sys.argv) < 2:
        sys.exit("Aufruf: uv run yolo.py <bild.jpg>")
    erg = Muenzerkenner().erkenne(sys.argv[1], config.RESULT_DIR / "ergebnis.jpg")
    print(f"{'Münzart':<10}{'Anzahl':>8}{'Wert':>12}")
    for p in erg["positionen"]:
        print(f"{p['bezeichnung']:<10}{p['anzahl']:>8}{format_euro(p['summe_cent']):>12}")
    print(f"{'Gesamt':<10}{erg['gesamt_anzahl']:>8}{format_euro(erg['gesamt_cent']):>12}")


if __name__ == "__main__":
    main()
