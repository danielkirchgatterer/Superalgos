#!/usr/bin/env python3
"""MQL5-Quelltext fuer g++ uebersetzbar machen -- nur Deklarationen.

Damit laesst sich der echte Inhalt von ``mql5/Include/RLFeatures.mqh``
uebersetzen und ausfuehren, statt ihn in Python nachzubilden.

**Die entscheidende Regel: es werden ausschliesslich Deklarationen
umgeschrieben, niemals Ausdruecke.** Wuerde dieses Skript eine Formel
anfassen, waere der Nachweis wertlos -- geprueft wuerde dann nicht mehr der
Code, der nach MetaTrader geht. Jede Regel unten ist darum auf eine
Deklarationsform beschraenkt und wird einzeln gezaehlt; ``--report`` listet
die Treffer, damit nachvollziehbar bleibt, was angefasst wurde.

Was uebrig bleibt und hier NICHT geprueft werden kann:
  * MetaTrader uebersetzt mit seinem eigenen Compiler. Die Reihenfolge, in
    der er Gleitkommaoperationen auswertet, kann von g++ abweichen; bei
    Summen ueber 96 Bars sind Abweichungen in den letzten Stellen moeglich.
    Deshalb liegt die Paritaetstoleranz bei 1e-5 und nicht bei 0.
  * Die Bars des Brokers sind andere als die hier eingespeisten.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# (Name, Muster, Ersatz). Reihenfolge ist bedeutsam: laengere Formen zuerst.
REGELN: list[tuple[str, str, str]] = [
    # #property strict ist eine Compiler-Anweisung ohne Entsprechung.
    ("property entfernt", r"^#property\s+\w+\s*$", "// (#property entfernt)"),
    # #include "RLScaler.mqh" wird vom Harness selbst eingebunden.
    ("include entfernt", r'^#include\s+"RLScaler\.mqh"\s*$',
     '// (RLScaler.mqh wird vom Harness eingebunden)'),
    # Parameter: const double &x[]  ->  const MqlArray<double>& x
    ("const-Array-Parameter", r"const\s+(double|float|int|datetime)\s*&\s*(\w+)\s*\[\s*\]",
     r"const MqlArray<\1>& \2"),
    # Parameter: double &x[]  ->  MqlArray<double>& x
    ("Array-Parameter", r"(?<!const\s)\b(double|float|int|datetime)\s*&\s*(\w+)\s*\[\s*\]",
     r"MqlArray<\1>& \2"),
    # Lokale dynamische Arrays: double tr[];  ->  MqlArray<double> tr;
    ("lokales dynamisches Array",
     r"^(\s*)(double|float|int|datetime)\s+((?:\w+\s*\[\s*\]\s*,\s*)*\w+\s*\[\s*\]\s*);",
     None),  # Sonderbehandlung unten
    # Konstanten-Arrays aus RLScaler.mqh: const double X[N] = {...};
    ("Konstanten-Array", r"^const\s+(double|string)\s+(\w+)\s*\[\s*\w+\s*\]\s*=\s*\{",
     r"const MqlArray<\1> \2 = {"),
]


def _lokale_arrays(zeile: str) -> tuple[str, int]:
    """``double a[], b[];`` -> ``MqlArray<double> a; MqlArray<double> b;``"""
    m = re.match(r"^(\s*)(double|float|int|datetime)\s+(.+);\s*$", zeile)
    if not m:
        return zeile, 0
    einrueck, typ, rest = m.groups()
    teile = [t.strip() for t in rest.split(",")]
    if not teile or not all(re.fullmatch(r"\w+\s*\[\s*\]", t) for t in teile):
        return zeile, 0
    namen = [re.sub(r"\s*\[\s*\]", "", t) for t in teile]
    neu = " ".join(f"MqlArray<{typ}> {n};" for n in namen)
    return f"{einrueck}{neu}", len(namen)


def transpile(src: str) -> tuple[str, dict[str, int]]:
    treffer: dict[str, int] = {}
    aus: list[str] = []
    for zeile in src.splitlines():
        # Kommentarzeilen unangetastet lassen.
        if zeile.lstrip().startswith("//"):
            aus.append(zeile)
            continue

        zeile2, n = _lokale_arrays(zeile)
        if n:
            treffer["lokales dynamisches Array"] = \
                treffer.get("lokales dynamisches Array", 0) + n
            aus.append(zeile2)
            continue

        for name, muster, ersatz in REGELN:
            if ersatz is None:
                continue
            zeile, k = re.subn(muster, ersatz, zeile)
            if k:
                treffer[name] = treffer.get(name, 0) + k
        aus.append(zeile)
    return "\n".join(aus) + "\n", treffer


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("quelle", type=Path)
    ap.add_argument("ziel", type=Path)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()

    src = a.quelle.read_text(encoding="utf-8")
    out, treffer = transpile(src)
    a.ziel.parent.mkdir(parents=True, exist_ok=True)
    a.ziel.write_text(out, encoding="utf-8")

    if a.report:
        print(f"{a.quelle.name} -> {a.ziel.name}")
        for k in sorted(treffer):
            print(f"  {k:32s} {treffer[k]:4d}")
        # Sicherung: in keiner Zeile darf eine Rechenoperation verschwunden sein.
        def ops(text: str) -> int:
            code = "\n".join(l for l in text.splitlines()
                             if not l.lstrip().startswith("//"))
            return sum(code.count(c) for c in "+-*/")
        vor, nach = ops(src), ops(out)
        print(f"  {'Rechenoperationen vor/nach':32s} {vor:4d} / {nach:4d}")
        if vor != nach:
            print("  FEHLER: Anzahl der Rechenoperationen hat sich geaendert.",
                  file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
