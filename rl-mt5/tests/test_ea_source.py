"""Pruefungen am Quelltext des EA.

Der EA laesst sich hier nicht kompilieren -- MetaEditor gibt es nur unter
Windows, und der uebersetzte Harness deckt nur ``RLFeatures.mqh`` ab. Diese
Tests halten darum die Stellen fest, an denen der EA von der Python-Seite
abhaengt. Sie beweisen keine Lauffaehigkeit; sie verhindern, dass eine
Aenderung auf der Python-Seite den EA stillschweigend auseinanderlaufen
laesst.
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EA = ROOT / "mql5" / "RLAgentEA.mq5"
PARITY = ROOT / "mql5" / "RLParityTest.mq5"


@pytest.fixture(scope="module")
def ea():
    return EA.read_text(encoding="utf-8")


def test_jeder_vom_nutzer_verlangte_input_existiert(ea):
    """Symbol, TF, Lot/Risiko, Max-Drawdown, Max-Spread, Magic Number."""
    pflicht = {
        "Timeframe": r"input ENUM_TIMEFRAMES\s+InpTimeframe",
        "festes Lot": r"input double\s+InpLots",
        "Risiko in %": r"input double\s+InpRiskPercent",
        "Max-Drawdown": r"input double\s+InpMaxDrawdownPct",
        "Max-Spread": r"input double\s+InpMaxSpreadUsd",
        "Magic Number": r"input ulong\s+InpMagic",
        "Modelldatei": r"input string\s+InpModelFile",
    }
    fehlt = [name for name, muster in pflicht.items()
             if not re.search(muster, ea)]
    assert not fehlt, f"Inputs fehlen im EA: {', '.join(fehlt)}"
    # Das Symbol kommt aus dem Chart (_Symbol); ein eigener Input dafuer waere
    # eine Fehlerquelle, weil CopyRates dann von einem anderen Symbol liest
    # als die Order geht. Das Manifest haelt das Trainingssymbol fest.
    assert "_Symbol" in ea


def test_mindest_und_maximalhaltedauer_kommen_aus_dem_export(ea):
    """-1 heisst: Wert aus dem Training, nicht Wert aus dem Dialog."""
    assert re.search(r"input int\s+InpMinHoldingBars\s*=\s*-1", ea)
    assert "RL_MIN_HOLDING" in ea and "RL_MAX_HOLDING" in ea


def test_zeitfeatures_werden_auf_die_trainingszeitbasis_gebracht(ea):
    """Ohne den Versatz rechnet der EA mit Serverzeit, Python mit UTC.

    Bei Tickmill sind das zwei bis drei Stunden Unterschied -- genau auf
    hour_sin/cos und dow_sin/cos. Siehe docs/PARITY.md.
    """
    assert "g_tz_offset" in ea
    assert re.search(r"t\[i\]\s*=\s*rates\[src\]\.time\s*-\s*g_tz_offset", ea), (
        "Der EA uebergibt die Rohzeit des Servers an RLComputeFeatures"
    )
    assert "TimeGMT()" in ea
    assert re.search(r"input bool\s+InpTimeFeaturesUtc", ea)
    assert re.search(r"input int\s+InpServerUtcOffsetHours", ea)
    # Im Tester kann TimeGMT modelliert sein; das muss protokolliert werden.
    assert "MQL_TESTER" in ea


def test_vorlauf_enthaelt_die_ema_konvergenz(ea):
    """RL_BARS_NEEDED, nicht RL_WARMUP_BARS -- der EMA vergisst nicht."""
    assert re.search(r"g_bars_needed\s*=\s*RL_BARS_NEEDED", ea)
    assert not re.search(r"g_bars_needed\s*=\s*RL_WARMUP_BARS", ea)


def test_paritaetstest_rechnet_ohne_zeitversatz():
    """bars.csv steht in UTC -- dort darf nichts verschoben werden.

    Sonst wuerde der Paritaetstest einen Versatz einrechnen, den die
    Referenzvektoren nicht haben, und einen Fehler melden, wo keiner ist.
    """
    src = PARITY.read_text(encoding="utf-8")
    assert "StringToTime" in src
    assert "g_tz_offset" not in src
