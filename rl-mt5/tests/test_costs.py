"""Kostenmodell: die Stressfaktoren der Sensitivitaetsanalyse.

Der angesetzte Spread ist eine Annahme. Diese Tests pruefen, dass ein
Stresslauf wirklich teurer rechnet, nicht nur anders heisst, und dass er als
eigene Variante gezaehlt wird -- sonst gilt ein Stressergebnis als zweites
Ergebnis derselben Konfiguration.
"""
import pytest

# ---------------------------------------------------------------------------
# Stressfaktoren fuer die Sensitivitaetsanalyse
# ---------------------------------------------------------------------------

def test_multiplikatoren_skalieren_spread_slippage_und_kommission():
    from rlmt5.config import Config
    basis = Config.load().cost_profile
    cfg = Config.load().with_overrides({"costs": {
        "spread_multiplier": 2.0, "slippage_multiplier": 3.0,
        "commission_multiplier": 0.0,
    }})
    p = cfg.cost_profile
    assert p.spread.typical_usd == pytest.approx(basis.spread.typical_usd * 2)
    assert p.spread.min_usd == pytest.approx(basis.spread.min_usd * 2)
    assert p.slippage.usd_per_side == pytest.approx(basis.slippage.usd_per_side * 3)
    assert p.commission.usd_per_lot_per_side == 0.0
    assert p.commission.pct_per_side == 0.0
    # Swap bleibt unberuehrt: er haengt an der Haltedauer, nicht am Handel.
    assert p.swap.long_pct_per_year == basis.swap.long_pct_per_year


def test_faktor_eins_laesst_das_profil_unveraendert():
    from rlmt5.config import Config
    a = Config.load().cost_profile
    b = Config.load().with_overrides({"costs": {
        "spread_multiplier": 1.0, "slippage_multiplier": 1.0,
        "commission_multiplier": 1.0,
    }}).cost_profile
    assert a.model_dump() == b.model_dump()
    assert b.name == a.name


def test_stresslauf_hat_einen_eigenen_fingerprint():
    """Ein Stresslauf darf nicht als dieselbe Variante gezaehlt werden."""
    from rlmt5.config import Config
    b = Config.load()
    s = b.with_overrides({"costs": {"spread_multiplier": 2.0}})
    assert s.fingerprint() != b.fingerprint()
    assert s.cost_profile.name != b.cost_profile.name


def test_hoeherer_spread_kostet_mehr():
    """Messung statt Zusicherung: derselbe Handel, doppelter Spread."""
    from rlmt5.config import Config
    from rlmt5.costs import CostModel
    normal = CostModel(Config.load().cost_profile)
    doppelt = CostModel(Config.load().with_overrides(
        {"costs": {"spread_multiplier": 2.0}}).cost_profile)
    a = normal.transaction_cost(0.1, 50000.0).total
    b = doppelt.transaction_cost(0.1, 50000.0).total
    assert b > a
    # Kommission und Slippage bleiben gleich, nur der Spread verdoppelt sich.
    # Eine Seite zahlt den halben Spread; ein Round-Trip zahlt ihn ganz.
    halber_spread = 0.5 * normal.spread_usd() * 0.1 * normal.contract_size
    assert b - a == pytest.approx(halber_spread, rel=1e-9)


def test_nullkosten_sind_erlaubt_und_setzen_den_handel_kostenfrei():
    """Faktor 0 als Diagnosereferenz: erkennt das Modell ueberhaupt Richtung?

    Der Swap bleibt dabei stehen -- er haengt an der Haltedauer und nicht am
    Handel, und ihn mit auf null zu setzen wuerde die Referenz verfaelschen.
    """
    from rlmt5.config import Config
    from rlmt5.costs import CostModel
    basis = Config.load().cost_profile
    cfg = Config.load().with_overrides({"costs": {
        "spread_multiplier": 0.0, "slippage_multiplier": 0.0,
        "commission_multiplier": 0.0,
    }})
    p = cfg.cost_profile
    assert p.spread.typical_usd == 0.0
    assert p.spread.min_usd == 0.0
    assert p.slippage.usd_per_side == 0.0
    assert p.swap.long_pct_per_year == basis.swap.long_pct_per_year
    assert CostModel(p).transaction_cost(0.1, 50000.0).total == 0.0
