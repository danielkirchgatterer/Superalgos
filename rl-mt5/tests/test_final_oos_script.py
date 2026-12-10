"""Das Skript fuer den gesperrten Block, ohne ihn zu verbrauchen.

Geprueft wird nur, was ohne Messung pruefbar ist: dass der Trockenlauf
nichts anfasst, dass er die Sperre und den Standardfehler nennt, und dass
eine Messung ohne ``--unlock`` nicht stattfindet. Das eigentliche Ergebnis
steht in ``artifacts/reports/final_oos.json`` und ist einmalig -- ein Test
darf es nicht erzeugen.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SKRIPT = ROOT / "scripts" / "14_final_oos.py"


def _lauf(*args):
    return subprocess.run([sys.executable, str(SKRIPT), *args],
                          capture_output=True, text=True, timeout=600)


@pytest.fixture(scope="module")
def vorher():
    """Protokollstand vor den Tests, damit ein Verbrauch auffaellt."""
    log = ROOT / "artifacts" / "experiments.jsonl"
    bericht = ROOT / "artifacts" / "reports" / "final_oos.json"
    n_oos = 0
    if log.exists():
        for zeile in log.read_text(encoding="utf-8").splitlines():
            try:
                if json.loads(zeile).get("kind") == "oos":
                    n_oos += 1
            except json.JSONDecodeError:
                continue
    inhalt = bericht.read_text(encoding="utf-8") if bericht.exists() else None
    return n_oos, inhalt


def test_trockenlauf_verbraucht_nichts(vorher):
    n_vorher, inhalt_vorher = vorher
    r = _lauf("--dry-run")
    if "Keine Kursdaten" in r.stdout:
        pytest.skip("Keine Kursdaten vorhanden")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Nichts gemessen" in r.stdout

    log = ROOT / "artifacts" / "experiments.jsonl"
    n_nachher = sum(
        1 for z in log.read_text(encoding="utf-8").splitlines()
        if z.strip().startswith("{") and '"kind": "oos"' in z
    ) if log.exists() else 0
    assert n_nachher == n_vorher, "Der Trockenlauf hat den Block verbraucht"

    bericht = ROOT / "artifacts" / "reports" / "final_oos.json"
    inhalt_nachher = bericht.read_text(encoding="utf-8") if bericht.exists() else None
    assert inhalt_nachher == inhalt_vorher, "Der Trockenlauf hat den Bericht geaendert"


def test_ohne_unlock_wird_nicht_gemessen():
    r = _lauf()
    if "Keine Kursdaten" in r.stdout:
        pytest.skip("Keine Kursdaten vorhanden")
    assert r.returncode == 0
    assert "--unlock setzen" in r.stdout


def test_trockenlauf_nennt_sperre_standardfehler_und_variante():
    r = _lauf("--dry-run", "--model", "ppo", "--features", "beide",
              "--reward", "pnl", "--min-holding", "6h")
    if "Keine Kursdaten" in r.stdout:
        pytest.skip("Keine Kursdaten vorhanden")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "locked               True" in r.stdout, (
        "Der Block muss als gesperrt ausgewiesen werden"
    )
    # Der Standardfehler gehoert VOR das Ergebnis: eine einzelne Messung auf
    # 12.169 Bars hat +-0,85 auf der annualisierten Sharpe.
    assert "Standardfehler" in r.stdout
    assert "H1/ppo/beide" in r.stdout and "reward=pnl" in r.stdout
    assert "min_hold=6" in r.stdout


def test_frueher_verwendungen_werden_gezaehlt():
    """Eine zweite Verwendung muss sichtbar sein, nicht nur verhindert."""
    r = _lauf("--dry-run")
    if "Keine Kursdaten" in r.stdout:
        pytest.skip("Keine Kursdaten vorhanden")
    zeile = [z for z in r.stdout.splitlines() if "Fruehere Verwendungen" in z]
    assert zeile, r.stdout
    assert zeile[0].split()[-1].isdigit()
