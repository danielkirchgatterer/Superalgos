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
inline int    MathMax(int a, int b) { return a > b ? a : b; }
inline int    MathMin(int a, int b) { return a < b ? a : b; }

// #property strict ist in MQL5 eine Compiler-Anweisung; hier wirkungslos.
#define property
