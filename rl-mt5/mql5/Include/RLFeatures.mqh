//+------------------------------------------------------------------+
//| RLFeatures.mqh                                                    |
//| Featureberechnung, identisch zu rlmt5/indicators.py und           |
//| rlmt5/features.py.                                                |
//|                                                                   |
//| Diese Datei ist der Teil des Projekts, bei dem Abweichungen am     |
//| teuersten sind: ein Indikator, der hier anders initialisiert wird  |
//| als in Python, erzeugt eine andere Beobachtung und damit eine      |
//| andere Aktion -- ohne Fehlermeldung. Darum wird hier nicht auf die |
//| eingebauten Indikatorhandles gesetzt, sondern jede Rekursion       |
//| explizit nachgebaut, mit derselben Startbedingung wie in Python.   |
//|                                                                   |
//| Drei Stellen, an denen MetaTrader und pandas gern auseinanderlaufen|
//|  1. Wilder-Glaettung (ATR, RSI): Startwert ist der einfache        |
//|     Mittelwert der ersten p Werte, danach y = (y*(p-1) + x)/p.     |
//|     iATR nutzt dieselbe Rekursion, aber nicht zwingend denselben   |
//|     Startwert, sobald der Chart weniger Bars hat.                  |
//|  2. EMA (MACD): alpha = 2/(p+1), y[0] = x[0]. Kein "SMA-Seed".     |
//|  3. Standardabweichung (Bollinger): Divisor N, nicht N-1. iBands   |
//|     rechnet ebenso, pandas.std() aber standardmaessig mit N-1.     |
//|                                                                   |
//| Indexkonvention: Alle Funktionen hier erwarten Zeitreihen, bei     |
//| denen Index 0 die AELTESTE Bar ist (wie in Python). Die Aufrufer   |
//| drehen die MetaTrader-Reihen vorher mit ArraySetAsSeries(..,false).|
//+------------------------------------------------------------------+
#property strict

#include "RLScaler.mqh"

#ifndef RL_BARS_NEEDED
#error "RLScaler.mqh ist zu alt: RL_BARS_NEEDED fehlt. Mit scripts/07_export_onnx.py neu exportieren, sonst rechnet der EA den MACD auf einer zu kurzen Reihe."
#endif

#ifndef RL_MIN_HOLDING
#error "RLScaler.mqh ist zu alt: RL_MIN_HOLDING fehlt. Mit scripts/07_export_onnx.py neu exportieren. Ein stilles 0 waere falsch: die Mindesthaltedauer bremst die Transaktionskosten und gehoert zur trainierten Politik."
#endif

//+------------------------------------------------------------------+
//| True Range. tr[0] ist nur high-low, weil kein Vorgaenger-Close    |
//| existiert -- genauso wie in indicators.py.                        |
//+------------------------------------------------------------------+
void RLTrueRange(const double &high[], const double &low[],
                 const double &close[], int n, double &tr[])
{
   ArrayResize(tr, n);
   if(n <= 0) return;
   tr[0] = high[0] - low[0];
   for(int i = 1; i < n; i++)
   {
      double a = high[i] - low[i];
      double b = MathAbs(high[i] - close[i - 1]);
      double c = MathAbs(low[i]  - close[i - 1]);
      tr[i] = MathMax(a, MathMax(b, c));
   }
}

//+------------------------------------------------------------------+
//| Wilder-Glaettung. out[i] ist NaN-Ersatz (EMPTY_VALUE) vor dem      |
//| Warmup; der Startwert bei i = p-1 ist der SMA der ersten p Werte.  |
//+------------------------------------------------------------------+
void RLWilder(const double &x[], int n, int period, double &out[])
{
   ArrayResize(out, n);
   for(int i = 0; i < n; i++) out[i] = EMPTY_VALUE;
   if(period <= 0 || n < period) return;

   double sum = 0.0;
   for(int i = 0; i < period; i++) sum += x[i];
   out[period - 1] = sum / period;
   for(int i = period; i < n; i++)
      out[i] = (out[i - 1] * (period - 1) + x[i]) / period;
}

//+------------------------------------------------------------------+
//| ATR = Wilder(TrueRange).                                          |
//+------------------------------------------------------------------+
void RLAtr(const double &high[], const double &low[], const double &close[],
           int n, int period, double &out[])
{
   double tr[];
   RLTrueRange(high, low, close, n, tr);
   RLWilder(tr, n, period, out);
}

//+------------------------------------------------------------------+
//| EMA mit alpha = 2/(p+1) und y[0] = x[0]. Kein SMA-Seed.           |
//+------------------------------------------------------------------+
void RLEma(const double &x[], int n, int period, double &out[])
{
   ArrayResize(out, n);
   if(n <= 0) return;
   double alpha = 2.0 / (period + 1.0);
   out[0] = x[0];
   for(int i = 1; i < n; i++)
      out[i] = alpha * x[i] + (1.0 - alpha) * out[i - 1];
}

//+------------------------------------------------------------------+
//| RSI nach Wilder. Die beiden Randfaelle sind ausdruecklich          |
//| behandelt, weil sie sonst 0/0 ergeben: kein Verlust -> 100,       |
//| kein Gewinn -> 0.                                                 |
//+------------------------------------------------------------------+
void RLRsi(const double &close[], int n, int period, double &out[])
{
   ArrayResize(out, n);
   for(int i = 0; i < n; i++) out[i] = EMPTY_VALUE;
   if(n < period + 1) return;

   double gain[], loss[];
   ArrayResize(gain, n); ArrayResize(loss, n);
   gain[0] = 0.0; loss[0] = 0.0;
   for(int i = 1; i < n; i++)
   {
      double d = close[i] - close[i - 1];
      gain[i] = (d > 0.0) ?  d : 0.0;
      loss[i] = (d < 0.0) ? -d : 0.0;
   }

   // Wilder auf gain/loss, Startwert = Mittel der ersten period Differenzen
   // (Index 1..period), genau wie in indicators.py.
   double ag[], al[];
   ArrayResize(ag, n); ArrayResize(al, n);
   for(int i = 0; i < n; i++) { ag[i] = EMPTY_VALUE; al[i] = EMPTY_VALUE; }

   double sg = 0.0, sl = 0.0;
   for(int i = 1; i <= period; i++) { sg += gain[i]; sl += loss[i]; }
   ag[period] = sg / period;
   al[period] = sl / period;
   for(int i = period + 1; i < n; i++)
   {
      ag[i] = (ag[i - 1] * (period - 1) + gain[i]) / period;
      al[i] = (al[i - 1] * (period - 1) + loss[i]) / period;
   }

   for(int i = period; i < n; i++)
   {
      if(al[i] == 0.0 && ag[i] == 0.0) out[i] = 50.0;
      else if(al[i] == 0.0)            out[i] = 100.0;
      else if(ag[i] == 0.0)            out[i] = 0.0;
      else
      {
         double rs = ag[i] / al[i];
         out[i] = 100.0 - 100.0 / (1.0 + rs);
      }
   }
}

//+------------------------------------------------------------------+
//| MACD-Linie, Signal und Histogramm.                                |
//+------------------------------------------------------------------+
void RLMacd(const double &close[], int n, int fast, int slow, int signal,
            double &macd[], double &sig[], double &hist[])
{
   double ef[], es[];
   RLEma(close, n, fast, ef);
   RLEma(close, n, slow, es);
   ArrayResize(macd, n);
   for(int i = 0; i < n; i++) macd[i] = ef[i] - es[i];
   RLEma(macd, n, signal, sig);
   ArrayResize(hist, n);
   for(int i = 0; i < n; i++) hist[i] = macd[i] - sig[i];
}

//+------------------------------------------------------------------+
//| Einfacher gleitender Mittelwert.                                  |
//+------------------------------------------------------------------+
void RLSma(const double &x[], int n, int period, double &out[])
{
   ArrayResize(out, n);
   for(int i = 0; i < n; i++) out[i] = EMPTY_VALUE;
   if(period <= 0 || n < period) return;
   // Die laufende Summe wird an jedem EMPTY_VALUE zurueckgesetzt. Ohne das
   // waere sie fuer den Rest der Reihe zerstoert: EMPTY_VALUE ist DBL_MAX,
   // und DBL_MAX wieder abzuziehen gibt die verlorenen Stellen nicht
   // zurueck. Gemerkt an atr_regime, das RLSma auf den ATR anwendet -- der
   // beginnt mit period-1 leeren Werten, und die Reihe kam als unendlich
   // heraus. Python (pandas rolling(min_periods=period)) liefert NaN,
   // solange ein NaN im Fenster steht, und danach wieder Werte; genau das
   // macht die Zaehlung gueltiger Werte hier nach.
   double sum = 0.0;
   int gueltig = 0;
   for(int i = 0; i < n; i++)
   {
      if(x[i] == EMPTY_VALUE) { sum = 0.0; gueltig = 0; continue; }
      sum += x[i];
      gueltig++;
      if(gueltig > period) { sum -= x[i - period]; gueltig = period; }
      if(gueltig == period) out[i] = sum / period;
   }
}

//+------------------------------------------------------------------+
//| Rollierende Standardabweichung mit Divisor N (ddof = 0).          |
//| Bewusst in zwei Durchgaengen und nicht ueber die Summe der        |
//| Quadrate: letzteres verliert bei BTC-Kursen um 100.000 so viele   |
//| Stellen, dass die Abweichung zu Python ueber der Paritaetstoleranz|
//| liegt.                                                            |
//+------------------------------------------------------------------+
void RLRollingStd(const double &x[], int n, int period, double &out[])
{
   ArrayResize(out, n);
   for(int i = 0; i < n; i++) out[i] = EMPTY_VALUE;
   if(period <= 0 || n < period) return;
   for(int i = period - 1; i < n; i++)
   {
      // Ein EMPTY_VALUE im Fenster macht das Ergebnis unbrauchbar; Python
      // liefert dort NaN. Also erst pruefen, dann rechnen.
      bool voll = true;
      for(int k = i - period + 1; k <= i; k++)
         if(x[k] == EMPTY_VALUE) { voll = false; break; }
      if(!voll) continue;
      double m = 0.0;
      for(int k = i - period + 1; k <= i; k++) m += x[k];
      m /= period;
      double v = 0.0;
      for(int k = i - period + 1; k <= i; k++)
      {
         double d = x[k] - m;
         v += d * d;
      }
      out[i] = MathSqrt(v / period);
   }
}

//+------------------------------------------------------------------+
//| Rollierender z-Score. Bei konstanter Reihe 0 statt unendlich.     |
//+------------------------------------------------------------------+
void RLRollingZScore(const double &x[], int n, int period, double &out[])
{
   double mean[], sd[];
   RLSma(x, n, period, mean);
   RLRollingStd(x, n, period, sd);
   ArrayResize(out, n);
   for(int i = 0; i < n; i++)
   {
      if(mean[i] == EMPTY_VALUE || sd[i] == EMPTY_VALUE) { out[i] = EMPTY_VALUE; continue; }
      out[i] = (sd[i] <= 0.0) ? 0.0 : (x[i] - mean[i]) / sd[i];
   }
}

//+------------------------------------------------------------------+
//| Perioden, wie sie das Manifest nennt. Muessen zur exportierten    |
//| Policy passen -- der Paritaetstest prueft genau das.              |
//+------------------------------------------------------------------+
//+------------------------------------------------------------------+
//| Hoechster und tiefster Wert der letzten period Bars, aktuelle     |
//| eingeschlossen. Eine EMPTY_VALUE im Fenster macht das Fenster     |
//| ungueltig, genau wie NaN in indicators._rolling.                  |
//+------------------------------------------------------------------+
void RLRollingMax(const double &x[], int n, int period, double &out[])
{
   ArrayResize(out, n);
   for(int i = 0; i < n; i++) out[i] = EMPTY_VALUE;
   if(period <= 0 || n < period) return;
   for(int i = period - 1; i < n; i++)
   {
      double best = -DBL_MAX;
      bool ok = true;
      for(int k = i - period + 1; k <= i; k++)
      {
         if(x[k] == EMPTY_VALUE) { ok = false; break; }
         if(x[k] > best) best = x[k];
      }
      if(ok) out[i] = best;
   }
}

void RLRollingMin(const double &x[], int n, int period, double &out[])
{
   ArrayResize(out, n);
   for(int i = 0; i < n; i++) out[i] = EMPTY_VALUE;
   if(period <= 0 || n < period) return;
   for(int i = period - 1; i < n; i++)
   {
      double best = DBL_MAX;
      bool ok = true;
      for(int k = i - period + 1; k <= i; k++)
      {
         if(x[k] == EMPTY_VALUE) { ok = false; break; }
         if(x[k] < best) best = x[k];
      }
      if(ok) out[i] = best;
   }
}

//+------------------------------------------------------------------+
//| Steigung der Regressionsgerade ueber die letzten period Bars,     |
//| in Werteinheiten je Bar. Die x-Achse ist 0..period-1, der Nenner  |
//| damit konstant -- dieselbe Formel wie indicators.linreg_slope:    |
//|                                                                   |
//|   slope = sum((x_i - x_bar) * y_i) / sum((x_i - x_bar)^2)         |
//|                                                                   |
//| Der Term mit y_bar faellt weg, weil sum(x_i - x_bar) = 0. Python  |
//| rechnet ihn aus; das Ergebnis ist dasselbe, aber die              |
//| Rundungsreihenfolge kann sich um die letzten Bits unterscheiden.  |
//| Deshalb wird hier wie dort mit (y_i - y_bar) gerechnet.           |
//+------------------------------------------------------------------+
void RLLinregSlope(const double &x[], int n, int period, double &out[])
{
   ArrayResize(out, n);
   for(int i = 0; i < n; i++) out[i] = EMPTY_VALUE;
   if(period < 2 || n < period) return;
   double x_bar = (period - 1) / 2.0;
   double nenner = 0.0;
   for(int k = 0; k < period; k++)
   {
      double dx = k - x_bar;
      nenner += dx * dx;
   }
   if(nenner <= 0.0) return;
   for(int i = period - 1; i < n; i++)
   {
      bool ok = true;
      double y_bar = 0.0;
      for(int k = i - period + 1; k <= i; k++)
      {
         if(x[k] == EMPTY_VALUE) { ok = false; break; }
         y_bar += x[k];
      }
      if(!ok) continue;
      y_bar /= period;
      double zaehler = 0.0;
      for(int k = 0; k < period; k++)
         zaehler += (k - x_bar) * (x[i - period + 1 + k] - y_bar);
      out[i] = zaehler / nenner;
   }
}

struct RLPeriods
{
   int atr, rsi, macd_fast, macd_slow, macd_signal, bollinger, sma_dist, volume_z;
   // Zweiter Merkmalssatz. Werden nur gelesen, wenn RL_FEATURE_COUNT > 10.
   int ret_mid, ret_long, trend_slope, vol_short, vol_long, atr_regime, range_pos;
};

void RLDefaultPeriods(RLPeriods &p)
{
   p.atr = 14; p.rsi = 14;
   p.macd_fast = 12; p.macd_slow = 26; p.macd_signal = 9;
   p.bollinger = 20; p.sma_dist = 50; p.volume_z = 96;
   p.ret_mid = 24; p.ret_long = 168; p.trend_slope = 24;
   p.vol_short = 12; p.vol_long = 168; p.atr_regime = 336; p.range_pos = 168;
}

//+------------------------------------------------------------------+
//| Die Features in genau der Reihenfolge von FEATURE_ORDER:           |
//|  0 log_return      1 atr_range       2 atr_body    3 atr_close_dist|
//|  4 rsi_centered    5 macd_atr        6 macd_hist_atr               |
//|  7 bb_width        8 volume_z        9 atr_rel                     |
//| Zweiter Satz, nur bei RL_FEATURE_COUNT >= 20:                      |
//| 10 ret_mid        11 ret_long       12 trend_slope  13 vol_ratio   |
//| 14 atr_regime     15 range_pos      16 hour_sin     17 hour_cos    |
//| 18 dow_sin        19 dow_cos                                       |
//|                                                                   |
//| Erwartet Reihen mit Index 0 = aelteste Bar. Schreibt nach          |
//| feat[bar * RL_FEATURE_COUNT + k]. Rueckgabe: erster Bar-Index, ab  |
//| dem alle Features gesetzt sind (der Warmup).                      |
//+------------------------------------------------------------------+
int RLComputeFeatures(const double &open[], const double &high[],
                      const double &low[], const double &close[],
                      const double &volume[], const datetime &times[], int n,
                      const RLPeriods &p, double &feat[])
{
   ArrayResize(feat, n * RL_FEATURE_COUNT);
   ArrayInitialize(feat, EMPTY_VALUE);
   if(n <= 1) return n;

   double atr[], rsi[], macd[], sig[], hist[], bbm[], bbs[], smad[], volz[];
   RLAtr(high, low, close, n, p.atr, atr);
   RLRsi(close, n, p.rsi, rsi);
   RLMacd(close, n, p.macd_fast, p.macd_slow, p.macd_signal, macd, sig, hist);
   RLSma(close, n, p.bollinger, bbm);
   RLRollingStd(close, n, p.bollinger, bbs);
   RLSma(close, n, p.sma_dist, smad);
   RLRollingZScore(volume, n, p.volume_z, volz);

   for(int i = 1; i < n; i++)
   {
      double a = atr[i];
      // Ohne ATR kein normiertes Feature. In Python wird hier NaN gesetzt,
      // nicht durch Null geteilt.
      if(a == EMPTY_VALUE || a <= 0.0) continue;

      int b = i * RL_FEATURE_COUNT;
      feat[b + 0] = (close[i] > 0.0 && close[i - 1] > 0.0)
                    ? MathLog(close[i] / close[i - 1]) : EMPTY_VALUE;
      feat[b + 1] = (high[i] - low[i]) / a;
      feat[b + 2] = (close[i] - open[i]) / a;
      // Abstand zum gleitenden Mittel, NICHT zum Vorgaenger-Close.
      feat[b + 3] = (smad[i] == EMPTY_VALUE) ? EMPTY_VALUE : (close[i] - smad[i]) / a;
      // rsi/100 - 0.5, also Spanne -0,5 .. +0,5. NICHT (rsi-50)/50.
      feat[b + 4] = (rsi[i] == EMPTY_VALUE) ? EMPTY_VALUE : rsi[i] / 100.0 - 0.5;
      feat[b + 5] = macd[i] / a;
      feat[b + 6] = hist[i] / a;
      // (upper - lower)/mid = 2 * n_std * std / mid. n_std kommt aus der
      // Config (features.periods.bollinger_std) und steht im Scaler-Header.
      feat[b + 7] = (bbm[i] == EMPTY_VALUE || bbs[i] == EMPTY_VALUE || bbm[i] <= 0.0)
                    ? EMPTY_VALUE
                    : (2.0 * RL_BOLLINGER_STD * bbs[i]) / bbm[i];
      feat[b + 8] = volz[i];
      feat[b + 9] = (close[i] > 0.0) ? a / close[i] : EMPTY_VALUE;
   }

   // ------------------------------------------------- zweiter Merkmalssatz
   // Nur rechnen, wenn die exportierte Policy sie auch erwartet. Ein Export
   // mit zehn Features darf hier nicht ueber den Rand des Arrays schreiben.
   if(RL_FEATURE_COUNT >= 20)
   {
      // Log-Kurse und Einbar-Log-Returns, Basis fuer Returns und Volatilitaet.
      double logc[], lr[];
      ArrayResize(logc, n);
      ArrayResize(lr, n);
      for(int i = 0; i < n; i++)
      {
         logc[i] = (close[i] > 0.0) ? MathLog(close[i]) : EMPTY_VALUE;
         lr[i] = EMPTY_VALUE;
      }
      for(int i = 1; i < n; i++)
         if(logc[i] != EMPTY_VALUE && logc[i - 1] != EMPTY_VALUE)
            lr[i] = logc[i] - logc[i - 1];

      double vol_mid[], vol_long_r[], vol_kurz[], vol_lang[];
      RLRollingStd(lr, n, p.ret_mid, vol_mid);
      RLRollingStd(lr, n, p.ret_long, vol_long_r);
      RLRollingStd(lr, n, p.vol_short, vol_kurz);
      RLRollingStd(lr, n, p.vol_long, vol_lang);

      double slope[], atr_sma[], hoch[], tief[];
      RLLinregSlope(close, n, p.trend_slope, slope);
      RLSma(atr, n, p.atr_regime, atr_sma);
      RLRollingMax(high, n, p.range_pos, hoch);
      RLRollingMin(low, n, p.range_pos, tief);

      for(int i = 1; i < n; i++)
      {
         double a2 = atr[i];
         if(a2 == EMPTY_VALUE || a2 <= 0.0) continue;
         int b = i * RL_FEATURE_COUNT;

         // 10 ret_mid, 11 ret_long: Mehrbar-Return, geteilt durch die
         // Volatilitaet derselben Laenge. sqrt(period) skaliert die
         // Einbar-Streuung auf die Fensterlaenge, wie in features.py.
         feat[b + 10] = EMPTY_VALUE;
         if(i >= p.ret_mid && logc[i] != EMPTY_VALUE
            && logc[i - p.ret_mid] != EMPTY_VALUE && vol_mid[i] != EMPTY_VALUE)
         {
            double vv = vol_mid[i] * MathSqrt((double)p.ret_mid);
            if(vv > 0.0) feat[b + 10] = (logc[i] - logc[i - p.ret_mid]) / vv;
         }
         feat[b + 11] = EMPTY_VALUE;
         if(i >= p.ret_long && logc[i] != EMPTY_VALUE
            && logc[i - p.ret_long] != EMPTY_VALUE && vol_long_r[i] != EMPTY_VALUE)
         {
            double vv = vol_long_r[i] * MathSqrt((double)p.ret_long);
            if(vv > 0.0) feat[b + 11] = (logc[i] - logc[i - p.ret_long]) / vv;
         }

         // 12 trend_slope: Steigung in ATR je Bar.
         feat[b + 12] = (slope[i] == EMPTY_VALUE) ? EMPTY_VALUE : slope[i] / a2;

         // 13 vol_ratio: kurze gegen lange realisierte Volatilitaet, logarithmiert.
         feat[b + 13] = EMPTY_VALUE;
         if(vol_kurz[i] != EMPTY_VALUE && vol_lang[i] != EMPTY_VALUE
            && vol_lang[i] > 0.0)
         {
            double verh = vol_kurz[i] / vol_lang[i];
            if(verh > 0.0) feat[b + 13] = MathLog(verh);
         }

         // 14 atr_regime: ATR gegen sein eigenes gleitendes Mittel.
         feat[b + 14] = EMPTY_VALUE;
         if(atr_sma[i] != EMPTY_VALUE && atr_sma[i] > 0.0)
         {
            double verh = a2 / atr_sma[i];
            if(verh > 0.0) feat[b + 14] = MathLog(verh);
         }

         // 15 range_pos: Lage des Schlusskurses in der Spanne, zentriert.
         // Bei Spanne 0 steht in Python 0.0, nicht NaN -- hier genauso.
         feat[b + 15] = EMPTY_VALUE;
         if(hoch[i] != EMPTY_VALUE && tief[i] != EMPTY_VALUE)
         {
            double spanne = hoch[i] - tief[i];
            feat[b + 15] = (spanne > 0.0)
                           ? (close[i] - tief[i]) / spanne - 0.5 : 0.0;
         }

         // 16-19 Tageszeit und Wochentag als Sinus/Kosinus-Paar.
         // MQL5 zaehlt day_of_week ab Sonntag, pandas' dayofweek ab Montag:
         // (dow + 6) % 7 rechnet um. Ohne diese Zeile waere das Feature um
         // einen Tag verschoben und die Paritaet unbemerkt verletzt.
         MqlDateTime st;
         TimeToStruct(times[i], st);
         double stunde = st.hour + st.min / 60.0;
         double tag = (double)((st.day_of_week + 6) % 7);
         feat[b + 16] = MathSin(2.0 * M_PI * stunde / 24.0);
         feat[b + 17] = MathCos(2.0 * M_PI * stunde / 24.0);
         feat[b + 18] = MathSin(2.0 * M_PI * tag / 7.0);
         feat[b + 19] = MathCos(2.0 * M_PI * tag / 7.0);
      }
   }

   // Warmup: erster Bar, ab dem jedes Feature gesetzt ist.
   int warm = n;
   for(int i = 1; i < n; i++)
   {
      bool alle = true;
      for(int k = 0; k < RL_FEATURE_COUNT; k++)
         if(feat[i * RL_FEATURE_COUNT + k] == EMPTY_VALUE) { alle = false; break; }
      if(alle) { warm = i; break; }
   }
   return warm;
}

//+------------------------------------------------------------------+
//| Skalieren und begrenzen, wie FeatureScaler.transform.             |
//| Reihenfolge: zentrieren, durch Streuung teilen, dann auf          |
//| +-RL_CLIP_SIGMA begrenzen. Wer erst begrenzt und dann teilt,      |
//| bekommt andere Werte.                                             |
//+------------------------------------------------------------------+
void RLScaleRow(double &row[])
{
   for(int k = 0; k < RL_FEATURE_COUNT; k++)
   {
      double s = (ScalerScale[k] == 0.0) ? 1.0 : ScalerScale[k];
      double v = (row[k] - ScalerCenter[k]) / s;
      if(RL_CLIP_SIGMA > 0.0)
      {
         if(v >  RL_CLIP_SIGMA) v =  RL_CLIP_SIGMA;
         if(v < -RL_CLIP_SIGMA) v = -RL_CLIP_SIGMA;
      }
      row[k] = v;
   }
}

//+------------------------------------------------------------------+
//| Beobachtung bauen: window Bars x RL_FEATURE_COUNT skalierte       |
//| Features, danach die drei Zustandswerte.                          |
//|                                                                   |
//| Das Fenster endet auf der Entscheidungsbar end_bar (einschliess-   |
//| lich). Die aelteste Bar des Fensters steht vorn, genau wie in      |
//| env.py. Rueckgabe false, wenn eine Bar des Fensters unvollstaendig |
//| ist -- dann darf nicht gehandelt werden.                          |
//+------------------------------------------------------------------+
bool RLBuildObservation(const double &feat[], int n, int end_bar, int window,
                        double position, double bars_in_position_norm,
                        double drawdown_norm, float &obs[])
{
   int need = window * RL_FEATURE_COUNT + 3;
   ArrayResize(obs, need);
   if(end_bar < window - 1 || end_bar >= n) return false;

   // Harter Vorlauf-Check. Dass kein Feature EMPTY_VALUE ist, genuegt
   // nicht: die Wilder- und SMA-Indikatoren liefern ab Bar 95 Werte, der
   // EMA im MACD braucht aber knapp 500 Bars, bis der Startwert keine
   // Rolle mehr spielt. Ohne diesen Check handelt der EA auf einer
   // Beobachtung, die rechnerisch gueltig aussieht und trotzdem von der
   // Python-Beobachtung abweicht. Siehe docs/PARITY.md.
   if(end_bar < RL_BARS_NEEDED - 1) return false;

   int w = 0;
   for(int bar = end_bar - window + 1; bar <= end_bar; bar++)
   {
      double row[];
      ArrayResize(row, RL_FEATURE_COUNT);
      for(int k = 0; k < RL_FEATURE_COUNT; k++)
      {
         double v = feat[bar * RL_FEATURE_COUNT + k];
         if(v == EMPTY_VALUE) return false;
         row[k] = v;
      }
      RLScaleRow(row);
      for(int k = 0; k < RL_FEATURE_COUNT; k++)
         obs[w++] = (float)row[k];
   }
   obs[w++] = (float)position;
   obs[w++] = (float)bars_in_position_norm;
   obs[w++] = (float)drawdown_norm;
   return true;
}
