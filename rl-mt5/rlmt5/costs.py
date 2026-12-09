"""Transaktions- und Haltekosten.

Alle Kosten werden in Konto-Waehrung (USD) gerechnet und beziehen sich auf
``lots * contract_size`` Basiseinheiten (bei BTCUSD mit ``contract_size = 1``
also auf BTC).

Vier Bestandteile
-----------------
Spread
    Beim Kauf wird zum Ask gefuellt, beim Verkauf zum Bid. Modelliert als
    halber Spread je Seite auf das gehandelte Volumen. Weitet sich um
    ``stress_multiplier``, wenn die Bar-Bewegung ``stress_return_atr``
    ATR-Einheiten uebersteigt - genau in solchen Bars will ein Agent
    typischerweise handeln, und genau dort ist der Spread teuer.

Slippage
    Fester Betrag je Seite auf das gehandelte Volumen.

Kommission
    Entweder je Lot und Seite (Tickmill: 0 auf Krypto) oder als Prozent des
    Nominalvolumens je Seite (FTMO: 0,0325 %).

Swap / Funding
    Faellt nur an, wenn eine Rollover-Zeit ueberschritten wird, nicht pro
    Bar. Tickmill laesst die ersten ``free_days`` Haltetage swapfrei und
    berechnet danach einen Jahressatz. Perpetuals (Binance) zahlen Funding je
    Intervall; positives Funding zahlt die Long-Seite.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import CostProfile


@dataclass(frozen=True)
class TradeCost:
    """Aufschluesselung der Kosten eines Positionswechsels."""

    spread: float
    slippage: float
    commission: float

    @property
    def total(self) -> float:
        return self.spread + self.slippage + self.commission


class CostModel:
    """Kostenrechner fuer ein Kostenprofil.

    Instanzen sind zustandslos; der Swap-Zaehler liegt im Environment, weil er
    zur Position gehoert, nicht zum Broker.
    """

    def __init__(self, profile: CostProfile):
        self.p = profile
        self.contract_size = float(profile.contract_size)

    # ------------------------------------------------------------- Spread
    def spread_usd(self, *, stressed: bool = False,
                   price: float | None = None) -> float:
        """Spread in USD je Einheit.

        Im Modus ``bps`` haengt er vom Kurs ab; dann ist ``price`` Pflicht.
        """
        s = self.p.spread
        if s.mode == "fixed_usd":
            value = float(s.typical_usd)
        elif s.mode == "bps":
            if price is None or not float(price) > 0.0:
                raise ValueError(
                    "spread.mode='bps' braucht den Kurs: spread_usd(price=...)."
                )
            value = float(price) * s.resolved_bps() / 10_000.0
            if stressed:
                value *= float(s.stress_multiplier)
            return max(value, float(price) * float(s.min_bps) / 10_000.0)
        elif s.mode == "fixed_points":
            raise NotImplementedError(
                "spread.mode='fixed_points' braucht die Point-Groesse des Symbols. "
                "Fuer BTCUSD 'fixed_usd' verwenden oder aus MT5-Daten ('from_data')."
            )
        elif s.mode == "from_data":
            raise ValueError(
                "spread.mode='from_data' wird vom Environment direkt aus der Spalte "
                "'spread_points' gelesen und nicht hier berechnet."
            )
        else:                                                   # pragma: no cover
            raise ValueError(f"spread.mode={s.mode!r} unbekannt.")
        if stressed:
            value *= float(s.stress_multiplier)
        return max(value, float(s.min_usd))

    # ------------------------------------------------- Transaktionskosten
    def transaction_cost(
        self,
        traded_lots: float,
        price: float,
        *,
        stressed: bool = False,
        spread_override_usd: float | None = None,
    ) -> TradeCost:
        """Kosten fuer das Handeln von ``traded_lots`` (immer positiv).

        Ein Wechsel von Long 0.1 auf Short 0.1 handelt 0.2 Lots: 0.1 zum
        Schliessen, 0.1 zum Oeffnen. Beide Seiten zahlen.
        """
        volume = abs(float(traded_lots))
        if volume <= 0.0:
            return TradeCost(0.0, 0.0, 0.0)
        units = volume * self.contract_size

        spread = spread_override_usd if spread_override_usd is not None \
            else self.spread_usd(stressed=stressed, price=price)
        spread_cost = units * spread * 0.5

        slip = self.p.slippage
        if slip.mode == "fixed_usd":
            slip_cost = units * float(slip.usd_per_side)
        elif slip.mode == "bps":
            slip_cost = units * float(price) * slip.resolved_bps_per_side() / 10_000.0
        else:
            slip_cost = 0.0

        com = self.p.commission
        if com.mode == "per_lot_per_side":
            com_cost = volume * float(com.usd_per_lot_per_side)
        elif com.mode == "percent_of_notional_per_side":
            com_cost = units * float(price) * float(com.pct_per_side) / 100.0
        else:
            com_cost = 0.0

        return TradeCost(spread_cost, slip_cost, com_cost)

    # --------------------------------------------------------------- Swap
    def swap_cost(
        self,
        position_lots: float,
        price: float,
        *,
        rollovers: int,
        nights_already_held: int,
    ) -> float:
        """Haltekosten fuer ``rollovers`` ueberschrittene Rollover-Zeitpunkte.

        Positives Ergebnis = Kosten, negatives = Ertrag.

        ``nights_already_held`` ist die Anzahl der Rollover, die diese
        Position bereits hinter sich hat. Damit wirkt ``free_days``: die
        ersten ``free_days`` Naechte sind frei, ab der naechsten wird
        berechnet.
        """
        if position_lots == 0.0 or rollovers <= 0:
            return 0.0
        sw = self.p.swap
        if sw.mode == "none":
            return 0.0

        units = abs(float(position_lots)) * self.contract_size
        notional = units * float(price)
        is_long = position_lots > 0.0

        if sw.mode == "funding_rate":
            # Perpetual-Funding: positiver Satz -> Long zahlt, Short erhaelt.
            rate = float(sw.funding_pct_per_interval) / 100.0
            per_event = notional * rate
            return per_event * rollovers * (1.0 if is_long else -1.0)

        # Bei percent_per_year / points_per_night zaehlen nur Naechte nach free_days.
        charged = max(0, rollovers - max(0, sw.free_days - nights_already_held))
        if charged <= 0:
            return 0.0

        if sw.mode == "percent_per_year":
            pct = float(sw.long_pct_per_year if is_long else sw.short_pct_per_year)
            per_night = notional * (pct / 100.0) / 365.0
            return per_night * charged
        if sw.mode == "points_per_night":
            raise NotImplementedError(
                "swap.mode='points_per_night' braucht die Point-Groesse des Symbols; "
                "aus MT5 per data.mt5_symbol_spec() lesen und in Prozent umrechnen."
            )
        raise ValueError(f"swap.mode={sw.mode!r} unbekannt.")   # pragma: no cover

    # ------------------------------------------------------------- Lots
    def round_lots(self, lots: float) -> float:
        """Auf das Lot-Raster des Brokers runden und auf max_lot begrenzen."""
        step = float(self.p.lot_step)
        value = float(np.floor(abs(lots) / step + 1e-9) * step)
        value = min(value, float(self.p.max_lot))
        if value < float(self.p.min_lot):
            value = 0.0
        return float(np.sign(lots) * value)


def rollovers_in_bar(
    index: pd.DatetimeIndex,
    *,
    rollover_hour: int,
    interval_hours: int | None = None,
) -> np.ndarray:
    """Rollover-Ereignisse INNERHALB jeder Bar.

    ``out[i]`` ist die Anzahl der Rollover-Zeitpunkte im halboffenen Intervall
    ``[t[i], t[i+1])`` - also waehrend Bar ``i``. Diese Semantik ist wichtig:
    das Environment rechnet Bar ``i+1`` mit der Position ab, die ab deren Open
    gehalten wird, und der Swap muss dieselbe Position treffen.

    Beispiel H1, Rollover um 00:00: die Bar 00:00 enthaelt den Rollover, die
    Bar 23:00 nicht. Waehlte man stattdessen ``(t[i], t[i+1]]``, waere der
    Swap um genau eine Bar verschoben.

    Fuer taegliche Swaps ``interval_hours=None`` (24 h), fuer
    Perpetual-Funding z. B. ``interval_hours=8``.

    Der Wert fuer die letzte Bar wird mit dem Median-Barabstand extrapoliert,
    weil es keinen Nachfolger gibt; diese Bar wird im Environment als
    Abrechnungsbar des letzten Schritts tatsaechlich benutzt.
    """
    n = len(index)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if index.tz is None:
        raise ValueError(
            "rollovers_in_bar braucht einen zeitzonenbehafteten Index. Ohne Zeitzone "
            "ist die Rollover-Zeit des Brokers nicht bestimmbar."
        )
    period_hours = 24 if interval_hours is None else int(interval_hours)
    period = pd.Timedelta(hours=period_hours)
    offset = pd.Timedelta(hours=rollover_hour % period_hours)
    epoch = pd.Timestamp("1970-01-01", tz="UTC")

    edges = index.tz_convert("UTC")
    if n > 1:
        step = pd.Timedelta(np.median(np.diff(edges.to_numpy()).astype("timedelta64[ns]")))
    else:
        step = period
    edges = edges.append(pd.DatetimeIndex([edges[-1] + step]))

    # Anzahl der Rollover-Zeitpunkte strikt vor jedem Rand:
    #   count(t) = ceil((t - offset) / period),  ceil(x/p) = -((-x) // p)
    delta = (edges - epoch) - offset
    counts = -((-delta) // period)
    counts = np.asarray(counts, dtype=np.int64)

    # Bewusst ueber Timedelta-Division, nicht ueber die internen Integer der
    # Zeitreihe: pandas speichert Zeitstempel je nach Version in Nanosekunden
    # oder Mikrosekunden. Ein festverdrahteter Faktor laesst diese Funktion
    # still 0 zurueckgeben - und damit saemtliche Swapkosten verschwinden.
    return np.diff(counts).astype(np.int64)
