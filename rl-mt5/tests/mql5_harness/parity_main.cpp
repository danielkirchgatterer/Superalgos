// Bildet den Ablauf von mql5/RLParityTest.mq5 nach: bars.csv lesen, Features
// mit RLFeatures.mqh berechnen, Beobachtung bauen, mit expect.csv vergleichen.
//
// Damit ist die ganze Kette geprueft, die auch im EA durchlaufen wird -- nicht
// nur einzelne Indikatoren. Gegen die Erwartungen, die Python exportiert hat,
// auf denselben Bars.
#include "mql5_shim.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "RLScaler.inc"
#include "RLFeatures.inc"

static std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::string cur;
  std::istringstream is(s);
  while (std::getline(is, cur, sep)) out.push_back(cur);
  return out;
}

// "2025.03.21 02:00" in Epoch-Sekunden UTC. Bewusst ohne timegm: das haengt
// an der Zeitzonen-Datenbank des Systems, MQL5 nicht. Reine Tagesarithmetik,
// damit die Zahl auf jedem Rechner dieselbe ist.
static datetime parse_mt5_time(const std::string& s) {
  int jahr = 0, mon = 0, tag = 0, std_ = 0, min_ = 0;
  if (std::sscanf(s.c_str(), "%d.%d.%d %d:%d", &jahr, &mon, &tag, &std_, &min_) < 5)
    return 0;
  // Tage seien seit 1970-01-01 gezaehlt (Howard Hinnants days_from_civil).
  int y = jahr - (mon <= 2 ? 1 : 0);
  int era = (y >= 0 ? y : y - 399) / 400;
  unsigned yoe = (unsigned)(y - era * 400);
  unsigned doy = (unsigned)((153 * (mon + (mon > 2 ? -3 : 9)) + 2) / 5 + tag - 1);
  unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  long long tage = (long long)era * 146097 + (long long)doe - 719468;
  return (datetime)(tage * 86400 + (long long)std_ * 3600 + (long long)min_ * 60);
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "Aufruf: parity <bars.csv> <expect.csv> [toleranz]\n");
    return 2;
  }
  const double tol = (argc > 3) ? std::atof(argv[3]) : 1e-5;

  std::ifstream fb(argv[1]);
  if (!fb) { std::fprintf(stderr, "bars.csv nicht lesbar\n"); return 3; }
  std::string line;
  std::getline(fb, line);                 // Kopfzeile

  MqlArray<double> o, h, l, c, v;
  MqlArray<datetime> t;
  int n = 0;
  while (std::getline(fb, line)) {
    if (line.size() < 5) continue;
    auto f = split(line, ';');
    if (f.size() < 6) continue;
    ArrayResize(o, n + 1); ArrayResize(h, n + 1); ArrayResize(l, n + 1);
    ArrayResize(c, n + 1); ArrayResize(v, n + 1); ArrayResize(t, n + 1);
    t[n] = parse_mt5_time(f[0]);
    o[n] = std::atof(f[1].c_str());
    h[n] = std::atof(f[2].c_str());
    l[n] = std::atof(f[3].c_str());
    c[n] = std::atof(f[4].c_str());
    v[n] = std::atof(f[5].c_str());
    n++;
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

  std::ifstream fe(argv[2]);
  if (!fe) { std::fprintf(stderr, "expect.csv nicht lesbar\n"); return 4; }
  std::getline(fe, line);                 // Kopfzeile

  const int need = RL_WINDOW * RL_FEATURE_COUNT + 3;
  int geprueft = 0, obs_fehler = 0, uebersprungen = 0;
  double max_abw = 0.0;
  int max_row = -1, max_k = -1;

  while (std::getline(fe, line)) {
    if (line.size() < 5) continue;
    auto f = split(line, ';');
    if ((int)f.size() < 2 + need) continue;
    int row = std::atoi(f[0].c_str());

    double pos    = std::atof(f[2 + need - 3].c_str());
    double bars_n = std::atof(f[2 + need - 2].c_str());
    double dd_n   = std::atof(f[2 + need - 1].c_str());

    MqlArray<float> obs;
    if (!RLBuildObservation(feat, n, row, RL_WINDOW, pos, bars_n, dd_n, obs)) {
      uebersprungen++;
      continue;
    }
    double zmax = 0.0; int zk = -1;
    for (int k = 0; k < need; ++k) {
      double want = std::atof(f[2 + k].c_str());
      double d = MathAbs((double)obs[k] - want);
      if (d > zmax) { zmax = d; zk = k; }
    }
    if (zmax > max_abw) { max_abw = zmax; max_row = row; max_k = zk; }
    if (zmax > tol) obs_fehler++;
    geprueft++;
  }

  std::printf("warmup %d\n", warm);
  std::printf("geprueft %d\n", geprueft);
  std::printf("uebersprungen %d\n", uebersprungen);
  std::printf("obs_fehler %d\n", obs_fehler);
  std::printf("max_abweichung %.6e\n", max_abw);
  std::printf("max_row %d\n", max_row);
  std::printf("max_element %d\n", max_k);
  // Uebersprungene Zeilen sind ein Fehlschlag, nicht nur eine Notiz: sie
  // heissen, dass der Vorlauf in bars.csv unter RL_BARS_NEEDED liegt und
  // der Test ueber die betroffenen Bars nichts aussagt.
  if (geprueft == 0 || uebersprungen > 0 || obs_fehler > 0) return 1;
  return 0;
}
