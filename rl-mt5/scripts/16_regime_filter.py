#!/usr/bin/env python3
"""Long/Flat-Regimefilter: die Loesung fuer ein kostendominiertes Problem.

    python scripts/16_regime_filter.py --timeframe D1 H4 H1

WARUM DIESER ANSATZ

Die Messungen in docs/RESULTS.md zeigen zwei Dinge. Erstens tragen die
zwanzig Preis- und Volumenmerkmale auf H1 kaum Richtungsinformation: die
Kostenhuerde liegt bei 51,8 % Trefferquote, gemessen wurden 50,4 bis 56,1 %
AUC. Zweitens war der Agent mit 710 Trades je Testfenster kostendominiert.

Daraus folgt nicht "mehr Modell", sondern "weniger Trades". Ein Long/Flat-
Filter dreht das Problem um:

  * Er muss keine Richtung vorhersagen, nur ein Regime erkennen. Trend und
    Volatilitaet sind weit staerker autokorreliert als Returns.
  * Er wechselt selten. Bei einem Wechsel je Quartal sind es 4 Round-Trips
    im Jahr, also 0,16 % Transaktionskosten statt der 2.364 USD des Agenten.
  * Er ist weniger als die ganze Zeit im Markt und zahlt damit weniger Swap.
    Auf einem Krypto-CFD mit 10 % p. a. ist das kein Nebeneffekt, sondern der
    groesste einzelne Posten eines Buy-and-Hold-Halters.
  * Short bleibt aus. Short gegen die historische Drift von BTC zu setzen ist
    die Wette, die der Agent auf dem gesperrten Block verloren hat -- nur in
    die andere Richtung.

DIE REGEL IST NICHT AUF DIESEN DATEN GEFITTET

Gemessen wird die Regel aus Faber (2007), "A Quantitative Approach to
Tactical Asset Allocation": long, wenn der Schlusskurs ueber dem
200-Tage-Durchschnitt liegt, sonst flat. 200 Tage sind von aussen vorgegeben
und nicht hier gewaehlt. Das ist der Punkt: eine Regel ohne freie Parameter
erhoeht die Overfitting-Latte nicht, weil es nichts zu suchen gab.

Die Spanne von 50 bis 400 Tagen wird mitgemessen, aber ausdruecklich NICHT
zur Auswahl benutzt. Sie beantwortet eine andere Frage: ob das Ergebnis auf
einem schmalen Grat steht oder ueber eine breite Spanne haelt. Das war eine
Anforderung von Anfang an.

Der gesperrte Out-of-Sample-Block wird nicht angefasst, auch nicht fuer einen
Blick. Er ist am 2026-12-10 verbraucht worden; ein zweiter Zugriff auf bekannte
Daten bleibt ein zweiter Zugriff, selbst mit einer Regel ohne freie Parameter.
Gemessen wird der Entwicklungsbereich -- derselbe Zeitraum, auf dem Agent und
Klassifikator gemessen wurden, also vergleichbar.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from rlmt5.benchmarks import buy_and_hold, constant_policy, signal_policy
from rlmt5.config import Config
from rlmt5.data import load_parquet, parquet_path
from rlmt5.dataset import build_dataset, segments_from_report
from rlmt5.features import FeatureScaler, compute_features
from rlmt5.splits import development_range

# Von aussen vorgegeben (Faber 2007). Nicht auf diesen Daten gewaehlt.
VORREGISTRIERT_TAGE = 200
# Nur zur Pruefung der Breite, nicht zur Auswahl.
SPANNE_TAGE = (50, 100, 150, 200, 250, 300, 400)


def regime_actions(close: np.ndarray, fenster_bars: int) -> np.ndarray:
    """Long (2) wenn Close ueber dem SMA liegt, sonst flat (1).

    Der SMA auf Bar ``i`` benutzt die Bars ``i-fenster+1 .. i``, also nur
    Informationen bis zum Schluss von Bar ``i``. Solange das Fenster nicht
    voll ist, bleibt die Politik flat -- nicht long, denn ein halb gefuellter
    Durchschnitt ist keine Entscheidungsgrundlage.
    """
    n = len(close)
    out = np.ones(n, dtype=np.int64)
    if fenster_bars <= 0 or n < fenster_bars:
        return out
    kumuliert = np.concatenate(([0.0], np.cumsum(close, dtype=np.float64)))
    sma = (kumuliert[fenster_bars:] - kumuliert[:-fenster_bars]) / fenster_bars
    out[fenster_bars - 1:] = np.where(close[fenster_bars - 1:] > sma, 2, 1)
    return out


def _zeit_im_markt(actions: np.ndarray) -> float:
    return float(np.mean(actions == 2))


def _calmar(m) -> float:
    """Rendite je Einheit Maximalverlust.

    Skalenfrei: Spread, Kommission und Swap sind proportional zur Lotgroesse,
    also skalieren Rendite und Maximalverlust gemeinsam. Wer den Filter auf
    dasselbe Verlustbudget wie Buy-and-Hold hochskaliert, bekommt genau diesen
    Faktor an Rendite. Darum ist das die Zahl, die zaehlt, wenn ein Filter den
    Drawdown senkt, ohne den Sharpe zu heben.
    """
    dd = float(m.max_drawdown)
    if dd <= 0.0:
        return 0.0
    return float(m.net_return) / dd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--timeframe", nargs="+", default=["D1", "H4", "H1"])
    ap.add_argument("--profile", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    basis = Config.load(args.config) if args.config else Config.load()
    ergebnisse: list[dict] = []

    for tf in args.timeframe:
        over: dict = {"timeframe": tf}
        if args.profile:
            over["costs"] = {"profile": args.profile}
        cfg = basis.with_overrides(over)
        res = cfg.resolved
        data_dir = ROOT / basis.data.cache_dir
        pfad = parquet_path(data_dir, cfg.data.symbol, tf, cfg.data.source)
        if not Path(pfad).exists():
            print(f"[{tf}] keine Kursdaten: {pfad}")
            continue
        df = load_parquet(pfad)
        n = len(df)
        dev = development_range(n, cfg)
        df_dev = df.iloc[dev.start:dev.end]

        quality = data_dir / (f"quality_{cfg.data.source}_{cfg.data.symbol}_{tf}.json")
        segments = segments_from_report(str(quality)) if quality.exists() else None

        # Der Filter braucht keine Merkmale. Das Environment braucht sie fuer
        # die Beobachtung, also wird ein Scaler gebaut -- die Politik liest ihn
        # nie. Er wird auf demselben Bereich gefittet, der gemessen wird; das
        # ist hier unbedenklich, weil keine Entscheidung von ihm abhaengt.
        feats = compute_features(df_dev, res.features, cfg.features.set)
        scaler = FeatureScaler.fit(
            feats, kind=cfg.features.scaler.kind,
            clip_sigma=cfg.features.clip.sigma if cfg.features.clip.enabled else None,
        )
        # Dataset auf der ganzen Reihe bauen und dann schneiden: die Abschnitte
        # aus dem Qualitaetsbericht sind auf die ganze Reihe indiziert, und der
        # Vorlauf der Merkmale soll aus Bars vor dem Bereich kommen, nicht aus
        # dem Bereich selbst.
        voll = build_dataset(df, cfg, scaler, segments=segments)
        ds = voll.slice(dev.start, dev.end)

        bh = buy_and_hold(ds, cfg, with_costs=True)
        bh_roh = buy_and_hold(ds, cfg, with_costs=False)
        flat = constant_policy(ds, cfg, 1)

        print("=" * 100)
        print(f"{tf}: Bar {dev.start:,} .. {dev.end:,}  "
              f"({df_dev.index[0].date()} .. {df_dev.index[-1].date()}, "
              f"{len(df_dev):,} Bars)  Profil {cfg.costs.profile}")
        se = (res.bars_per_year / max(len(df_dev), 1)) ** 0.5
        print(f"  Standardfehler einer Sharpe-Schaetzung +-{se:.2f}")
        print(f"  {'Politik':34s} {'Sharpe':>8s} {'Rendite':>10s} "
              f"{'MaxDD':>8s} {'Rd/DD':>7s} {'Trades':>7s} {'imMarkt':>8s} "
              f"{'Kosten':>11s}")
        print(f"  {'Buy-and-Hold (mit Kosten)':34s} {bh.sharpe:+8.2f} "
              f"{bh.net_return:+9.1%} {bh.max_drawdown:7.1%} "
              f"{_calmar(bh):+7.2f} {bh.n_trades:7d} {1.0:7.0%} "
              f"{bh.total_costs:11,.0f}")
        print(f"  {'Buy-and-Hold (ohne Kosten)':34s} {bh_roh.sharpe:+8.2f} "
              f"{bh_roh.net_return:+9.1%} {bh_roh.max_drawdown:7.1%} "
              f"{_calmar(bh_roh):+7.2f} {bh_roh.n_trades:7d} {1.0:7.0%} "
              f"{0:11,.0f}")
        print(f"  {'Dauerhaft flat':34s} {flat.sharpe:+8.2f} "
              f"{flat.net_return:+9.1%} {flat.max_drawdown:7.1%} "
              f"{0.0:+7.2f} {flat.n_trades:7d} {0.0:7.0%} "
              f"{flat.total_costs:11,.0f}")

        je_tf: list[dict] = []
        for tage in SPANNE_TAGE:
            bars = res.timeframe.to_bars(f"{tage}d")
            if bars >= len(df_dev):
                continue
            actions = regime_actions(ds.close, bars)
            m = signal_policy(ds, cfg, actions)
            im_markt = _zeit_im_markt(actions)
            marke = "  <-- vorregistriert" if tage == VORREGISTRIERT_TAGE else ""
            print(f"  {'SMA ' + str(tage) + 'd Long/Flat':34s} {m.sharpe:+8.2f} "
                  f"{m.net_return:+9.1%} {m.max_drawdown:7.1%} "
                  f"{_calmar(m):+7.2f} {m.n_trades:7d} {im_markt:7.0%} "
                  f"{m.total_costs:11,.0f}{marke}")
            je_tf.append({
                "timeframe": tf, "sma_days": tage, "sma_bars": bars,
                "preregistered": tage == VORREGISTRIERT_TAGE,
                "sharpe": m.sharpe, "sortino": m.sortino,
                "net_return": m.net_return, "max_drawdown": m.max_drawdown,
                "n_trades": m.n_trades, "win_rate": m.win_rate,
                "profit_factor": m.profit_factor,
                "time_in_market": im_markt, "total_costs": m.total_costs,
                "return_over_drawdown": _calmar(m),
                "bh_return_over_drawdown": _calmar(bh),
                "bh_sharpe": bh.sharpe, "bh_net_return": bh.net_return,
                "bh_max_drawdown": bh.max_drawdown,
                "bh_raw_sharpe": bh_roh.sharpe,
                "standard_error": se,
                "dev_start": str(df_dev.index[0]), "dev_end": str(df_dev.index[-1]),
                "dev_bars": len(df_dev),
            })

        if je_tf:
            vor = [e for e in je_tf if e["preregistered"]]
            sharpes = [e["sharpe"] for e in je_tf]
            besser = sum(1 for e in je_tf if e["sharpe"] > e["bh_sharpe"])
            dd_besser = sum(1 for e in je_tf
                            if e["max_drawdown"] < e["bh_max_drawdown"])
            cal_besser = sum(1 for e in je_tf if e["return_over_drawdown"]
                             > e["bh_return_over_drawdown"])
            calmars = [e["return_over_drawdown"] for e in je_tf]
            print(f"\n  Breite ueber alle {len(je_tf)} Fenster, "
                  f"nicht ein ausgewaehltes:")
            print(f"    Sharpe   {besser}/{len(je_tf)} ueber Buy-and-Hold, "
                  f"{min(sharpes):+.2f} .. {max(sharpes):+.2f}, "
                  f"Median {float(np.median(sharpes)):+.2f} "
                  f"gegen {bh.sharpe:+.2f}")
            print(f"    MaxDD    {dd_besser}/{len(je_tf)} unter Buy-and-Hold, "
                  f"Median {float(np.median([e['max_drawdown'] for e in je_tf])):.1%} "
                  f"gegen {bh.max_drawdown:.1%}")
            print(f"    Rd/DD    {cal_besser}/{len(je_tf)} ueber Buy-and-Hold, "
                  f"Median {float(np.median(calmars)):+.2f} "
                  f"gegen {_calmar(bh):+.2f}")
            if vor:
                v = vor[0]
                d = v["sharpe"] - v["bh_sharpe"]
                print(f"  Vorregistriert ({VORREGISTRIERT_TAGE}d): "
                      f"{v['sharpe']:+.2f} gegen Buy-and-Hold {v['bh_sharpe']:+.2f}, "
                      f"Abstand {d:+.2f} = {d/se:+.1f} Standardfehler")
        ergebnisse.extend(je_tf)

    if not ergebnisse:
        print("Nichts gemessen.")
        return 1

    ziel = Path(args.out) if args.out else (
        ROOT / basis.run.artifacts_dir / "reports" / "regime_filter.json")
    ziel.parent.mkdir(parents=True, exist_ok=True)
    ziel.write_text(json.dumps(ergebnisse, indent=2) + "\n")
    print(f"\nBericht: {ziel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
