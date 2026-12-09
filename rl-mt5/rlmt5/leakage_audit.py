"""Ausfuehrbare Pruefung auf Look-ahead-Bias und Data Leakage.

Die Tests in ``tests/test_no_lookahead.py`` laufen auf synthetischen Reihen.
Dieses Modul fuehrt dieselben Pruefungen auf den echten Daten und der echten
Konfiguration durch, mit der auch trainiert wird. Der Unterschied ist nicht
akademisch: eine Konfiguration kann einen Indikator so skalieren, dass sein
Warmup kuerzer ist als das Fenster, und dann steht in den ersten Bars ein
Wert, der auf unvollstaendiger Rueckschau beruht.

Jede Pruefung ist ein Gegenbeweis-Versuch: sie veraendert die Zukunft und
prueft, ob sich die Vergangenheit mitbewegt. Bewegt sie sich, ist Leakage da.

Die Pruefungen geben ``AuditFinding``-Objekte zurueck. ``severity`` ist
``"fehler"`` fuer nachgewiesenes Leakage, ``"warnung"`` fuer einen Zustand,
der zu Leakage fuehren kann, und ``"ok"`` fuer eine bestandene Pruefung.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .dataset import build_dataset
from .features import FEATURE_ORDER, FeatureScaler, compute_features
from .splits import development_range, final_oos_range, walk_forward_folds

log = logging.getLogger(__name__)


@dataclass
class AuditFinding:
    name: str
    severity: str          # ok | warnung | fehler
    message: str
    detail: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.severity == "ok"

    def line(self) -> str:
        mark = {"ok": "OK     ", "warnung": "WARNUNG", "fehler": "FEHLER "}[self.severity]
        return f"[{mark}] {self.name}: {self.message}"


# ---------------------------------------------------------------------------
# Einzelpruefungen
# ---------------------------------------------------------------------------

def check_features_are_causal(
    df: pd.DataFrame, cfg: Config, *, cut_fraction: float = 0.6, factor: float = 9.0
) -> AuditFinding:
    """Features bis zum Schnitt duerfen sich nicht aendern, wenn danach alles anders ist.

    Das ist die zentrale Pruefung. Ein ``shift(-1)``, ein ``center=True`` oder
    ein auf der ganzen Reihe berechneter Mittelwert faellt hier sofort auf.
    """
    res = cfg.resolved
    base = compute_features(df, res.features, cfg.features.set)
    cut = int(len(df) * cut_fraction)

    tampered = df.copy()
    cols = [c for c in ("open", "high", "low", "close", "volume") if c in tampered.columns]
    tampered.loc[tampered.index[cut:], cols] = (
        tampered.loc[tampered.index[cut:], cols].to_numpy() * factor
    )
    after = compute_features(tampered, res.features, cfg.features.set)

    a = base.iloc[:cut].to_numpy(dtype=np.float64)
    b = after.iloc[:cut].to_numpy(dtype=np.float64)
    both_nan = np.isnan(a) & np.isnan(b)
    diff = np.where(both_nan, 0.0, np.abs(a - b))
    diff = np.nan_to_num(diff, nan=np.inf)
    worst = float(diff.max()) if diff.size else 0.0

    if worst > 1e-9:
        bad = np.unravel_index(int(np.argmax(diff)), diff.shape)
        name = base.columns[bad[1]]
        return AuditFinding(
            "Kausalitaet der Features", "fehler",
            f"Feature {name!r} aendert sich bei Bar {bad[0]} um {worst:.3g}, "
            f"obwohl nur Bars ab {cut} veraendert wurden.",
            {"max_abs_diff": worst, "feature": str(name), "bar": int(bad[0])},
        )
    return AuditFinding(
        "Kausalitaet der Features", "ok",
        f"{len(base.columns)} Features auf {cut:,} Bars unveraendert, "
        f"obwohl Bars ab {cut:,} mit Faktor {factor} verfaelscht wurden.",
        {"max_abs_diff": worst, "checked_bars": cut, "n_features": len(base.columns)},
    )


def check_warmup_is_nan(df: pd.DataFrame, cfg: Config) -> AuditFinding:
    """Vor dem Warmup darf kein Feature einen Wert haben.

    Ein Indikator, der mit zu wenig Rueckschau schon rechnet, liefert einen
    Wert, der strukturell anders ist als alle spaeteren - das Modell lernt
    daran den Episodenanfang statt den Markt.
    """
    res = cfg.resolved
    feats = compute_features(df, res.features, cfg.features.set)
    warm = res.features.warmup_bars
    head = feats.iloc[:warm]
    n_set = int(np.isfinite(head.to_numpy(dtype=np.float64)).sum())
    if n_set > 0:
        return AuditFinding(
            "Warmup", "fehler",
            f"{n_set} gesetzte Werte in den ersten {warm} Bars, erwartet 0.",
            {"warmup_bars": warm, "finite_values": n_set},
        )
    first_valid = int(np.isfinite(feats.to_numpy(dtype=np.float64)).all(axis=1).argmax())
    return AuditFinding(
        "Warmup", "ok",
        f"erste {warm} Bars sind NaN, erster vollstaendiger Bar ist {first_valid}.",
        {"warmup_bars": warm, "first_valid_bar": first_valid},
    )


def check_scaler_sees_only_train(
    df: pd.DataFrame, cfg: Config, *, train_end: int
) -> AuditFinding:
    """Der Scaler darf sich nicht aendern, wenn Daten nach ``train_end`` sich aendern."""
    res = cfg.resolved
    def _fit(frame: pd.DataFrame) -> FeatureScaler:
        feats = compute_features(frame.iloc[:train_end], res.features, cfg.features.set)
        return FeatureScaler.fit(
            feats, kind=cfg.features.scaler.kind,
            clip_sigma=cfg.features.clip.sigma if cfg.features.clip.enabled else None,
        )

    a = _fit(df)
    tampered = df.copy()
    cols = [c for c in ("open", "high", "low", "close", "volume") if c in tampered.columns]
    tampered.loc[tampered.index[train_end:], cols] = (
        tampered.loc[tampered.index[train_end:], cols].to_numpy() * 7.0
    )
    b = _fit(tampered)

    dc = float(np.max(np.abs(np.asarray(a.center) - np.asarray(b.center))))
    dsc = float(np.max(np.abs(np.asarray(a.scale) - np.asarray(b.scale))))
    if max(dc, dsc) > 1e-12:
        return AuditFinding(
            "Scaler nur auf Train", "fehler",
            f"Scaler-Parameter aendern sich (Zentrum {dc:.3g}, Streuung {dsc:.3g}), "
            f"obwohl nur Bars ab {train_end:,} veraendert wurden.",
            {"center_diff": dc, "scale_diff": dsc},
        )
    return AuditFinding(
        "Scaler nur auf Train", "ok",
        f"Zentrum und Streuung unveraendert, gefittet auf {a.fit_rows:,} Zeilen "
        f"bis Bar {train_end:,}.",
        {"fit_rows": a.fit_rows, "fit_end": str(a.fit_end)},
    )


def check_fill_is_next_open(df: pd.DataFrame, cfg: Config) -> AuditFinding:
    """Eine Aktion auf Bar i muss zum Open von i+1 ausgefuehrt werden.

    Gegenprobe mit einer kuenstlichen Luecke: steigt der Kurs zwischen
    Close(i) und Open(i+1) um 50 %, darf ein Agent, der auf Bar i kauft,
    diesen Sprung nicht vereinnahmen.
    """
    from .env import TradingEnv
    from .data_quality import Segment
    from .dataset import EnvDataset

    n = 40
    close = np.full(n, 100.0)
    open_ = np.full(n, 100.0)
    # Luecke genau an Bar 20: Close(19)=100, Open(20)=150.
    open_[20:] = 150.0
    close[20:] = 150.0
    idx = pd.date_range("2024-01-01 06:00", periods=n, freq="1h", tz="UTC")
    ds = EnvDataset(
        features=np.zeros((n, len(FEATURE_ORDER)), dtype=np.float32),
        open_=open_, high=np.maximum(open_, close) + 1.0,
        low=np.minimum(open_, close) - 1.0, close=close,
        atr=np.full(n, 10.0), rollovers=np.zeros(n, dtype=np.int64),
        valid=np.ones(n, dtype=bool), index=idx,
        segments=(Segment(start=0, end=n, start_time=str(idx[0]), end_time=str(idx[-1])),),
        feature_names=tuple(FEATURE_ORDER), timeframe=cfg.timeframe, symbol="TEST",
    )
    sub = cfg.with_overrides({
        "features": {"window": 1},
        "env": {"episode": {"length": 30, "min_start_offset": 0},
                "limits": {"max_holding": 1000, "max_drawdown_stop": 0.99}},
        "costs": {"profile": cfg.costs.profile},
    })
    env = TradingEnv(ds, sub, mode="eval")
    env.reset()
    # Bis Bar 19 flat bleiben, dann auf Bar 19 kaufen.
    while env.i < 19:
        env.step(1)
    eq_before = env.equity
    env.step(2)          # Long auf Bar 19 -> Fill zum Open(20) = 150
    gain = env.equity - eq_before
    if gain > 0.01:
        return AuditFinding(
            "Fill zum naechsten Open", "fehler",
            f"Kauf auf Bar 19 bringt {gain:+.2f} USD Gewinn aus der Kurslueke - "
            f"der Fill erfolgte offenbar zum Close von Bar 19.",
            {"gain": float(gain)},
        )
    return AuditFinding(
        "Fill zum naechsten Open", "ok",
        f"Kauf vor einer Kurslueke von +50 % bringt {gain:+.2f} USD "
        f"(nur Kosten), der Sprung wird nicht vereinnahmt.",
        {"gain": float(gain)},
    )


def check_oos_is_untouched(n_bars: int, cfg: Config) -> AuditFinding:
    """Kein Trainings-, Validierungs- oder Testfenster darf in den OOS-Block reichen."""
    oos = final_oos_range(n_bars, cfg)
    if oos is None:
        return AuditFinding(
            "OOS gesperrt", "warnung",
            "Kein finaler Out-of-Sample-Block konfiguriert. Es gibt damit keine "
            "Datenmenge, auf der das Ergebnis nicht durch Modellauswahl verfaelscht ist.",
            {},
        )
    dev = development_range(n_bars, cfg)
    if dev.end > oos.start:
        return AuditFinding(
            "OOS gesperrt", "fehler",
            f"Entwicklungsbereich endet bei {dev.end:,}, OOS beginnt bei {oos.start:,}.",
            {"dev_end": dev.end, "oos_start": oos.start},
        )
    worst = 0
    for fold in walk_forward_folds(n_bars, cfg):
        for rng in (fold.train, fold.val, fold.test):
            worst = max(worst, rng.end)
            if rng.end > oos.start:
                return AuditFinding(
                    "OOS gesperrt", "fehler",
                    f"Fold {fold.number} reicht bis Bar {rng.end:,}, "
                    f"OOS beginnt bei {oos.start:,}.",
                    {"fold": fold.number, "reach": rng.end, "oos_start": oos.start},
                )
    return AuditFinding(
        "OOS gesperrt", "ok",
        f"Alle Fenster enden bei Bar {worst:,}, OOS beginnt bei {oos.start:,} "
        f"({oos.length:,} Bars gesperrt, locked={cfg.walkforward.final_oos.locked}).",
        {"max_reach": worst, "oos_start": oos.start, "oos_bars": oos.length},
    )


def check_purge_between_windows(n_bars: int, cfg: Config) -> AuditFinding:
    """Zwischen den Fenstern muss der konfigurierte Purge-Abstand liegen."""
    purge = cfg.resolved.walkforward.purge
    warm = cfg.resolved.features.warmup_bars
    folds = walk_forward_folds(n_bars, cfg)
    for fold in folds:
        g1 = fold.val.start - fold.train.end
        g2 = fold.test.start - fold.val.end
        if g1 < purge or g2 < purge:
            return AuditFinding(
                "Purge zwischen Fenstern", "fehler",
                f"Fold {fold.number}: Abstand Train->Val {g1}, Val->Test {g2}, "
                f"erwartet mindestens {purge}.",
                {"fold": fold.number, "train_val": g1, "val_test": g2, "purge": purge},
            )
    sev, msg = "ok", (
        f"{len(folds)} Folds halten {purge} Bars Abstand zwischen den Fenstern."
    )
    if purge < warm:
        sev = "warnung"
        msg = (
            f"{len(folds)} Folds halten {purge} Bars Abstand, aber der "
            f"Feature-Warmup ist {warm} Bars. Die ersten Bars des naechsten "
            f"Fensters beruhen damit auf Rueckschau in das vorige Fenster. "
            f"Das ist kein Leakage in die Zukunft, verzerrt aber die "
            f"Unabhaengigkeit der Fenster. walkforward.purge auf mindestens "
            f"{warm} Bars setzen."
        )
    return AuditFinding("Purge zwischen Fenstern", sev, msg,
                        {"purge": purge, "warmup_bars": warm, "n_folds": len(folds)})


def check_episodes_do_not_span_gaps(
    df: pd.DataFrame, cfg: Config, segments=None
) -> AuditFinding:
    """Eine Episode darf keine Datenluecke ueberspannen."""
    res = cfg.resolved
    feats_train = compute_features(df, res.features, cfg.features.set)
    scaler = FeatureScaler.fit(
        feats_train, kind=cfg.features.scaler.kind,
        clip_sigma=cfg.features.clip.sigma if cfg.features.clip.enabled else None,
    )
    ds = build_dataset(df, cfg, scaler, segments=segments)
    segs = ds.tradable_segments(min_bars=2)
    if not segs:
        return AuditFinding(
            "Episoden ueberspannen keine Luecken", "fehler",
            "Kein handelbarer Abschnitt gefunden.", {},
        )
    # Innerhalb eines Abschnitts sind Spruenge bis ``max_gap_bars`` erlaubt.
    # Jeder tolerierte Sprung verfaelscht an seiner Nahtstelle aber den
    # Log-Return und die True Range: ein Sprung ueber vier Stunden geht als
    # Ein-Stunden-Bewegung in die Features ein.
    step = pd.Timedelta(minutes=cfg.tf.minutes)
    # ``max_gap_bars`` zaehlt FEHLENDE Bars (data_quality: missing = d/step - 1).
    # Ein erlaubter Wert von n heisst also: Abstand bis n+1 Bars.
    allowed = int(cfg.data.quality.max_gap_bars)
    limit = step * (allowed + 1.5)
    worst_gap = pd.Timedelta(0)
    n_jumps = 0
    for seg in segs:
        d = np.diff(ds.index[seg.start:seg.end].to_numpy())
        if not len(d):
            continue
        big = d > np.timedelta64(step)
        n_jumps += int(big.sum())
        if big.any():
            worst_gap = max(worst_gap, pd.Timedelta(d[big].max()))
        if pd.Timedelta(d.max()) > limit:
            return AuditFinding(
                "Episoden ueberspannen keine Luecken", "fehler",
                f"Abschnitt [{seg.start}, {seg.end}) enthaelt einen Sprung von "
                f"{pd.Timedelta(d.max())}, erlaubt sind {allowed} fehlende "
                f"Bar(s), also ein Abstand bis {limit}.",
                {"segment": [seg.start, seg.end], "max_gap": str(pd.Timedelta(d.max())),
                 "max_gap_bars": allowed},
            )
    total = sum(seg.length for seg in segs)
    if n_jumps:
        return AuditFinding(
            "Episoden ueberspannen keine Luecken", "warnung",
            f"{len(segs)} Abschnitte mit {total:,} Bars. {n_jumps} tolerierte "
            f"Luecke(n) innerhalb der Abschnitte, groesste {worst_gap} "
            f"(data.quality.max_gap_bars={allowed} fehlende Bars). An diesen "
            f"Nahtstellen sind Log-Return und True Range zu gross, weil die "
            f"Zeitspanne laenger ist als eine Bar. max_gap_bars auf 0 setzen, "
            f"um jede Luecke zur Segmentgrenze zu machen.",
            {"n_segments": len(segs), "tradable_bars": total,
             "tolerated_jumps": n_jumps, "largest_gap": str(worst_gap),
             "max_gap_bars": allowed},
        )
    return AuditFinding(
        "Episoden ueberspannen keine Luecken", "ok",
        f"{len(segs)} handelbare Abschnitte mit {total:,} Bars, "
        f"kein Zeitsprung innerhalb eines Abschnitts.",
        {"n_segments": len(segs), "tradable_bars": total},
    )


def check_reward_independent_of_future(cfg: Config) -> AuditFinding:
    """Der Reward von Schritt i darf nicht von Bars ab i+2 abhaengen.

    Bar i+1 geht ein, weil dort gefuellt und zum Close abgerechnet wird.
    Alles danach darf keinen Einfluss haben.
    """
    from .data_quality import Segment
    from .dataset import EnvDataset
    from .env import TradingEnv

    n = 40
    rng = np.random.default_rng(3)
    close = 100.0 + np.cumsum(rng.normal(0, 1.0, n))
    open_ = np.concatenate(([close[0]], close[:-1]))

    def _run(prices_close, prices_open):
        ds = EnvDataset(
            features=np.zeros((n, len(FEATURE_ORDER)), dtype=np.float32),
            open_=prices_open.copy(),
            high=np.maximum(prices_open, prices_close) + 1.0,
            low=np.minimum(prices_open, prices_close) - 1.0,
            close=prices_close.copy(), atr=np.full(n, 10.0),
            rollovers=np.zeros(n, dtype=np.int64), valid=np.ones(n, dtype=bool),
            index=pd.date_range("2024-01-01 06:00", periods=n, freq="1h", tz="UTC"),
            segments=(Segment(start=0, end=n, start_time="", end_time=""),),
            feature_names=tuple(FEATURE_ORDER), timeframe=cfg.timeframe, symbol="TEST",
        )
        sub = cfg.with_overrides({
            "features": {"window": 1},
            "env": {"episode": {"length": 30, "min_start_offset": 0},
                    "limits": {"max_holding": 1000, "max_drawdown_stop": 0.99}},
        })
        env = TradingEnv(ds, sub, mode="eval")
        env.reset()
        rewards = []
        for a in (2, 2, 0, 1, 2, 2, 0):
            _, r, term, trunc, _ = env.step(a)
            rewards.append(r)
            if term or trunc:
                break
        return rewards

    base = _run(close, open_)
    # Alles ab Bar 9 verfaelschen; die ersten 7 Rewards nutzen Bars bis 8.
    c2, o2 = close.copy(), open_.copy()
    c2[9:] *= 11.0
    o2[9:] *= 11.0
    after = _run(c2, o2)
    d = max(abs(a - b) for a, b in zip(base, after))
    if d > 1e-12:
        return AuditFinding(
            "Reward ohne Zukunftswissen", "fehler",
            f"Reward aendert sich um {d:.3g}, obwohl nur Bars ab 9 veraendert wurden.",
            {"max_abs_diff": float(d)},
        )
    return AuditFinding(
        "Reward ohne Zukunftswissen", "ok",
        f"{len(base)} Rewards unveraendert, obwohl Bars ab 9 mit Faktor 11 verfaelscht wurden.",
        {"max_abs_diff": float(d), "n_rewards": len(base)},
    )


# ---------------------------------------------------------------------------
# Gesamtlauf
# ---------------------------------------------------------------------------

def run_audit(
    df: pd.DataFrame,
    cfg: Config,
    *,
    segments=None,
    train_end: int | None = None,
    n_bars_full: int | None = None,
    full_df: pd.DataFrame | None = None,
) -> list[AuditFinding]:
    """Alle Pruefungen auf den echten Daten und der echten Konfiguration.

    ``df`` kann ein Ausschnitt sein, denn die Kausalitaetspruefung berechnet
    die Features zweimal und ist auf der ganzen Historie teuer. Fenster- und
    Segmentpruefungen brauchen dagegen die volle Laenge: ``n_bars_full`` und
    ``full_df`` geben sie an, sonst wird ``df`` verwendet.
    """
    n_sub = len(df)
    n_full = int(n_bars_full if n_bars_full is not None else n_sub)
    frame_full = full_df if full_df is not None else df
    if train_end is None:
        train_end = int(n_sub * 0.6)
    return [
        check_features_are_causal(df, cfg),
        check_warmup_is_nan(df, cfg),
        check_scaler_sees_only_train(df, cfg, train_end=train_end),
        check_fill_is_next_open(df, cfg),
        check_reward_independent_of_future(cfg),
        check_oos_is_untouched(n_full, cfg),
        check_purge_between_windows(n_full, cfg),
        check_episodes_do_not_span_gaps(frame_full, cfg, segments=segments),
    ]


def audit_summary(findings: list[AuditFinding]) -> str:
    n_err = sum(f.severity == "fehler" for f in findings)
    n_warn = sum(f.severity == "warnung" for f in findings)
    lines = [f.line() for f in findings]
    lines.append("")
    if n_err:
        lines.append(
            f"{n_err} Pruefung(en) fehlgeschlagen. Die Ergebnisse der Pipeline "
            f"sind damit nicht belastbar, solange das nicht behoben ist."
        )
    elif n_warn:
        lines.append(
            f"Alle {len(findings)} Pruefungen ohne nachgewiesenes Leakage, "
            f"{n_warn} Warnung(en) - siehe oben."
        )
    else:
        lines.append(f"Alle {len(findings)} Pruefungen bestanden.")
    return "\n".join(lines)
