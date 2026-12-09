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


# ---------------------------------------------------------------------------
# Spread und Slippage als Anteil des Kurses
# ---------------------------------------------------------------------------



def test_relatives_profil_stimmt_am_referenzkurs_mit_dem_festen_ueberein():
    """Die Kalibrierung ist nur dann sauber, wenn beide Modelle sich am
    Referenzkurs treffen. Sonst waere der Wechsel eine verdeckte
    Kostensenkung und kein Modellwechsel."""
    from rlmt5.config import Config
    from rlmt5.costs import CostModel
    base = Config.load(None)
    fest = CostModel(base.with_overrides({"costs": {"profile": "tickmill"}}).cost_profile)
    rel = CostModel(base.with_overrides({"costs": {"profile": "tickmill_relativ"}}).cost_profile)
    ref = 90_000.0
    a = fest.transaction_cost(0.1, ref).total
    b = rel.transaction_cost(0.1, ref).total
    assert a == pytest.approx(b, rel=1e-9), (a, b)


def test_relative_kosten_sind_kursunabhaengig_in_prozent():
    from rlmt5.config import Config
    from rlmt5.costs import CostModel
    base = Config.load(None)
    cm = CostModel(base.with_overrides({"costs": {"profile": "tickmill_relativ"}}).cost_profile)
    anteile = [cm.transaction_cost(0.1, px).total / (0.1 * px)
               for px in (4_000.0, 30_000.0, 120_000.0)]
    assert anteile[0] == pytest.approx(anteile[1], rel=1e-9)
    assert anteile[1] == pytest.approx(anteile[2], rel=1e-9)


def test_festes_profil_ist_in_prozent_kursabhaengig():
    """Die Gegenprobe: genau das ist der Mangel, den das relative Profil
    behebt. Faktor 13 ueber den Kursbereich der Datenreihe."""
    from rlmt5.config import Config
    from rlmt5.costs import CostModel
    base = Config.load(None)
    cm = CostModel(base.with_overrides({"costs": {"profile": "tickmill"}}).cost_profile)
    tief = cm.transaction_cost(0.1, 8_000.0).total / (0.1 * 8_000.0)
    hoch = cm.transaction_cost(0.1, 120_000.0).total / (0.1 * 120_000.0)
    assert tief / hoch == pytest.approx(15.0, rel=0.01)


def test_bps_modus_verlangt_den_kurs():
    from rlmt5.config import Config
    from rlmt5.costs import CostModel
    base = Config.load(None)
    cm = CostModel(base.with_overrides({"costs": {"profile": "tickmill_relativ"}}).cost_profile)
    with pytest.raises(ValueError, match="braucht den Kurs"):
        cm.spread_usd()


def test_bps_ohne_bps_und_ohne_referenzkurs_wird_abgelehnt():
    from rlmt5.config import SpreadCfg
    with pytest.raises(ValueError, match="reference_price_usd"):
        SpreadCfg(mode="bps", typical_usd=24.9).resolved_bps()


def test_stressaufschlag_wirkt_auch_relativ():
    from rlmt5.config import Config
    from rlmt5.costs import CostModel
    base = Config.load(None)
    cm = CostModel(base.with_overrides({"costs": {"profile": "tickmill_relativ"}}).cost_profile)
    px = 50_000.0
    normal = cm.spread_usd(price=px)
    stress = cm.spread_usd(price=px, stressed=True)
    assert stress == pytest.approx(normal * 3.0, rel=1e-9)


def test_kostenfaktor_wirkt_auch_im_bps_modus():
    """Der Stresstest muss auf beiden Profilen gleich wirken. Waere er im
    relativen Profil wirkungslos, haette ein dort gefundener Vorteil den
    Stresstest nur deshalb bestanden, weil nichts gestresst wurde."""
    from rlmt5.config import Config
    from rlmt5.costs import CostModel
    base = Config.load(None)
    px = 90_000.0
    for prof in ("tickmill", "tickmill_relativ"):
        eins = CostModel(base.with_overrides(
            {"costs": {"profile": prof}}).cost_profile)
        drei = CostModel(base.with_overrides(
            {"costs": {"profile": prof, "spread_multiplier": 3.0,
                       "slippage_multiplier": 3.0}}).cost_profile)
        a = eins.transaction_cost(0.1, px).total
        b = drei.transaction_cost(0.1, px).total
        assert b == pytest.approx(3.0 * a, rel=1e-9), (prof, a, b)
