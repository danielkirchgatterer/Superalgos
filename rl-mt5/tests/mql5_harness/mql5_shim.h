// Minimale MQL5-Umgebung, damit RLFeatures.mqh mit g++ uebersetzt werden kann.
//
// Zweck: den echten MQL5-Quelltext uebersetzen und ausfuehren, statt ihn in
// Python nachzubilden. Damit ist nachgewiesen, dass der Code uebersetzt und
// welche Zahlen er liefert. Was weiter offen bleibt: MetaTrader kann in
// seinem eigenen Compiler eine andere Auswertungsreihenfolge waehlen, und
// die Brokerbars sind andere als die hier eingespeisten.
//
// Nachgebaut wird nur, was RLFeatures.mqh benutzt. Die MQL5-Semantik, auf
// die es hier ankommt:
//   * double ist IEEE-754 binary64, wie C++ double.
//   * Arrays werden als "double &x[]" uebergeben, also per Referenz. Hier
//     steht dafuer MqlArray<double>&, das sich mit [] genauso benutzt.
//   * ArrayResize behaelt vorhandene Elemente, ArrayInitialize setzt alle.
//   * EMPTY_VALUE ist DBL_MAX, nicht NaN. Das ist wichtig: Vergleiche mit
//     EMPTY_VALUE muessen anschlagen, Vergleiche mit NaN tun das nie.
#pragma once

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#define EMPTY_VALUE DBL_MAX

typedef std::string string;

template <class T>
struct MqlArray {
  std::vector<T> v;
  MqlArray() {}
  MqlArray(std::initializer_list<T> init) : v(init) {}
  T& operator[](int i) { return v[(size_t)i]; }
  const T& operator[](int i) const { return v[(size_t)i]; }
  int size() const { return (int)v.size(); }
};

template <class T>
int ArrayResize(MqlArray<T>& a, int n) {
  a.v.resize((size_t)(n < 0 ? 0 : n));
  return a.size();
}

template <class T>
void ArrayInitialize(MqlArray<T>& a, T value) {
  for (size_t i = 0; i < a.v.size(); ++i) a.v[i] = value;
}

template <class T>
int ArraySize(const MqlArray<T>& a) { return a.size(); }

inline double MathMax(double a, double b) { return a > b ? a : b; }
inline double MathMin(double a, double b) { return a < b ? a : b; }
inline double MathAbs(double a) { return std::fabs(a); }
inline double MathSqrt(double a) { return std::sqrt(a); }
inline double MathLog(double a) { return std::log(a); }
inline double MathSin(double a) { return std::sin(a); }
inline double MathCos(double a) { return std::cos(a); }
inline int    MathMax(int a, int b) { return a > b ? a : b; }
inline int    MathMin(int a, int b) { return a < b ? a : b; }

// M_PI ist in MQL5 als Konstante vorhanden.
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// datetime ist in MQL5 Sekunden seit 1970-01-01 UTC, als vorzeichenbehaftete
// 64-Bit-Zahl. TimeToStruct zerlegt sie; day_of_week ist dort 0 = Sonntag,
// waehrend pandas' dayofweek 0 = Montag meint. Die Umrechnung steht im
// Feature-Code, nicht hier, damit sie im echten MQL5-Quelltext sichtbar ist.
typedef long long datetime;

struct MqlDateTime {
  int year, mon, day, hour, min, sec, day_of_week, day_of_year;
};

inline void TimeToStruct(datetime t, MqlDateTime& s) {
  // Bewusst ohne <ctime>: gmtime haengt an der Zeitzonen-Datenbank des
  // Systems, TimeToStruct in MQL5 nicht. Reine Arithmetik auf UTC.
  long long tage = t / 86400;
  long long rest = t % 86400;
  if (rest < 0) { rest += 86400; tage -= 1; }
  s.hour = (int)(rest / 3600);
  s.min  = (int)((rest % 3600) / 60);
  s.sec  = (int)(rest % 60);
  // 1970-01-01 war ein Donnerstag (4), 0 = Sonntag.
  long long dow = (tage + 4) % 7;
  if (dow < 0) dow += 7;
  s.day_of_week = (int)dow;
  // Datum nur so weit, wie der Feature-Code es braucht.
  s.year = 1970; s.mon = 1; s.day = 1; s.day_of_year = (int)(tage % 365);
}

// #property strict ist in MQL5 eine Compiler-Anweisung; hier wirkungslos.
#define property
