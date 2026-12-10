// Faehrt die Featureberechnung aus RLFeatures.mqh auf Bars von stdin und
// schreibt die Beobachtung nach stdout. Damit vergleicht
// tests/test_mql5_compiled.py den uebersetzten MQL5-Code mit Python.
//
// Eingabe (Text, Leerzeichen/Zeilenumbrueche getrennt):
//   n window
//   dann n Zeilen: open high low close volume
// Ausgabe:
//   Zeile 1: warmup
//   Zeile 2: n*RL_FEATURE_COUNT rohe Featurewerte (EMPTY_VALUE als "nan")
//   Zeile 3: Laenge der Beobachtung, dann die Werte fuer end_bar = n-1
#include "mql5_shim.h"

#include <cstdio>
#include <iostream>
#include <iomanip>

#include "RLScaler.inc"
#include "RLFeatures.inc"

int main() {
  int n = 0, window = 0;
  if (!(std::cin >> n >> window)) return 2;

  MqlArray<double> o, h, l, c, v;
  MqlArray<datetime> t;
  ArrayResize(o, n); ArrayResize(h, n); ArrayResize(l, n); ArrayResize(c, n);
  ArrayResize(v, n); ArrayResize(t, n);
  // Je Bar sechs Zahlen: open high low close volume zeit(Epoch-Sekunden).
  for (int i = 0; i < n; ++i) {
    long long sek = 0;
    if (!(std::cin >> o[i] >> h[i] >> l[i] >> c[i] >> v[i] >> sek)) return 3;
    t[i] = (datetime)sek;
  }

  RLPeriods p;
  p.atr = RL_PERIOD_ATR;
  p.rsi = RL_PERIOD_RSI;
  p.macd_fast = RL_PERIOD_MACD_FAST;
  p.macd_slow = RL_PERIOD_MACD_SLOW;
  p.macd_signal = RL_PERIOD_MACD_SIGNAL;
  p.bollinger = RL_PERIOD_BOLLINGER;
  p.sma_dist = RL_PERIOD_SMA_DIST;
  p.volume_z = RL_PERIOD_VOLUME_Z;
  p.ret_mid = RL_PERIOD_RET_MID;
  p.ret_long = RL_PERIOD_RET_LONG;
  p.trend_slope = RL_PERIOD_TREND_SLOPE;
  p.vol_short = RL_PERIOD_VOL_SHORT;
  p.vol_long = RL_PERIOD_VOL_LONG;
  p.atr_regime = RL_PERIOD_ATR_REGIME;
  p.range_pos = RL_PERIOD_RANGE_POS;

  MqlArray<double> feat;
  int warm = RLComputeFeatures(o, h, l, c, v, t, n, p, feat);

  std::cout << warm << "\n";
  std::cout << std::setprecision(17);
  for (int i = 0; i < n * RL_FEATURE_COUNT; ++i) {
    if (feat[i] == EMPTY_VALUE) std::cout << "nan";
    else std::cout << feat[i];
    std::cout << (i + 1 == n * RL_FEATURE_COUNT ? '\n' : ' ');
  }

  MqlArray<float> obs;
  bool ok = RLBuildObservation(feat, n, n - 1, window, 0.0, 0.0, 0.0, obs);
  if (!ok) {
    std::cout << "0\n";
  } else {
    std::cout << ArraySize(obs) << "\n";
    for (int i = 0; i < ArraySize(obs); ++i)
      std::cout << obs[i] << (i + 1 == ArraySize(obs) ? '\n' : ' ');
  }
  return 0;
}
