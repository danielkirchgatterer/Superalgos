//+------------------------------------------------------------------+
//| RLParityTest.mq5                                                  |
//| Prueft, ob MQL5 dieselbe Beobachtung und dieselbe Aktion erzeugt   |
//| wie Python.                                                       |
//|                                                                   |
//| Warum die Bars aus einer Datei kommen und nicht aus dem Chart:     |
//| Im Strategy Tester liegen die Bars des Brokers vor, Python hat auf |
//| Binance-Bars gerechnet. Ein Test gegen den Chart wuerde also       |
//| Datenunterschiede messen und nicht die Rechenvorschrift. Erst wenn |
//| die Formel nachweislich stimmt, ist ein Vergleich auf Brokerbars   |
//| aussagekraeftig -- und der gehoert in einen zweiten Schritt.       |
//|                                                                   |
//| Als Skript im Terminal starten. Dateien gehoeren nach MQL5/Files:  |
//|   <name>.bars.csv     Bars, auf denen Python gerechnet hat         |
//|   <name>.expect.csv   erwartete Beobachtung und Aktion je Bar      |
//|   <name>.onnx         die exportierte Policy                       |
//| und RLScaler.mqh nach MQL5/Include.                                |
//+------------------------------------------------------------------+
#property copyright "rl-mt5"
#property version   "1.00"
#property strict
#property script_show_inputs

#include "Include/RLFeatures.mqh"

input string InpBarsFile   = "H1_penalized_tickmill.bars.csv";
input string InpExpectFile = "H1_penalized_tickmill.expect.csv";
input string InpModelFile  = "H1_penalized_tickmill.onnx";
input double InpTolerance  = 1.0e-5;     // erlaubte Abweichung je Featurewert
input int    InpMaxReport  = 10;         // so viele Abweichungen ausfuehrlich

//+------------------------------------------------------------------+
//| Eine Semikolon-Zeile in Felder zerlegen.                          |
//+------------------------------------------------------------------+
int SplitLine(const string line, string &out[])
{
   return StringSplit(line, ';', out);
}

//+------------------------------------------------------------------+
//| bars.csv lesen. Index 0 ist die erste (aelteste) Zeile.           |
//+------------------------------------------------------------------+
int LoadBars(const string file, double &o[], double &h[], double &l[],
             double &c[], double &v[], datetime &t[])
{
   int fh = FileOpen(file, FILE_READ | FILE_TXT | FILE_ANSI);
   if(fh == INVALID_HANDLE)
   {
      PrintFormat("FileOpen(%s) fehlgeschlagen, Fehler %d. Liegt die Datei in "
                  "MQL5/Files?", file, GetLastError());
      return -1;
   }
   // Kopfzeile verwerfen.
   if(!FileIsEnding(fh)) FileReadString(fh);

   int cap = 4096, n = 0;
   ArrayResize(o, cap); ArrayResize(h, cap); ArrayResize(l, cap);
   ArrayResize(c, cap); ArrayResize(v, cap); ArrayResize(t, cap);
   while(!FileIsEnding(fh))
   {
      string line = FileReadString(fh);
      if(StringLen(line) < 5) continue;
      string f[];
      if(SplitLine(line, f) < 6) continue;
      if(n >= cap)
      {
         cap *= 2;
         ArrayResize(o, cap); ArrayResize(h, cap); ArrayResize(l, cap);
         ArrayResize(c, cap); ArrayResize(v, cap); ArrayResize(t, cap);
      }
      // Spalte 0 ist die Zeit im Format "2025.03.21 02:00". StringToTime
      // liest sie als Serverzeit; die Vorlage schreibt UTC.
      t[n] = StringToTime(f[0]);
      o[n] = StringToDouble(f[1]);
      h[n] = StringToDouble(f[2]);
      l[n] = StringToDouble(f[3]);
      c[n] = StringToDouble(f[4]);
      v[n] = StringToDouble(f[5]);
      n++;
   }
   FileClose(fh);
   ArrayResize(o, n); ArrayResize(h, n); ArrayResize(l, n);
   ArrayResize(c, n); ArrayResize(v, n); ArrayResize(t, n);
   return n;
}

//+------------------------------------------------------------------+
void OnStart()
{
   PrintFormat("Paritaetstest. Fenster %d x %d Features, Toleranz %.1e",
               RL_WINDOW, RL_FEATURE_COUNT, InpTolerance);

   double o[], h[], l[], c[], v[];
   datetime t[];
   int n = LoadBars(InpBarsFile, o, h, l, c, v, t);
   if(n <= 0) return;
   PrintFormat("%d Bars geladen aus %s", n, InpBarsFile);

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

   double feat[];
   int warm = RLComputeFeatures(o, h, l, c, v, t, n, p, feat);
   PrintFormat("Features berechnet, Warmup %d Bars (erwartet %d)",
               warm, RL_WARMUP_BARS);

   long onnx = OnnxCreate(InpModelFile, ONNX_DEFAULT);
   bool mit_modell = (onnx != INVALID_HANDLE);
   if(!mit_modell)
      PrintFormat("Hinweis: OnnxCreate(%s) fehlgeschlagen (Fehler %d). "
                  "Es werden nur die Beobachtungen geprueft, nicht die Aktionen.",
                  InpModelFile, GetLastError());
   else
   {
      const long in_shape[]  = {1, RL_WINDOW * RL_FEATURE_COUNT + 3};
      const long out_shape[] = {1, 3};
      OnnxSetInputShape(onnx, 0, in_shape);
      OnnxSetOutputShape(onnx, 0, out_shape);
   }

   int fh = FileOpen(InpExpectFile, FILE_READ | FILE_TXT | FILE_ANSI);
   if(fh == INVALID_HANDLE)
   {
      PrintFormat("FileOpen(%s) fehlgeschlagen, Fehler %d.",
                  InpExpectFile, GetLastError());
      if(mit_modell) OnnxRelease(onnx);
      return;
   }
   if(!FileIsEnding(fh)) FileReadString(fh);   // Kopfzeile

   int need = RL_WINDOW * RL_FEATURE_COUNT + 3;
   int geprueft = 0, obs_fehler = 0, akt_fehler = 0, uebersprungen = 0, berichtet = 0;
   double max_abw = 0.0;
   int max_at_row = -1, max_at_k = -1;

   while(!FileIsEnding(fh))
   {
      string line = FileReadString(fh);
      if(StringLen(line) < 5) continue;
      string f[];
      int cnt = SplitLine(line, f);
      if(cnt < 2 + need) continue;

      int row = (int)StringToInteger(f[0]);
      int erwartete_aktion = (int)StringToInteger(f[1]);

      // Die drei Zustandswerte stehen am Ende der erwarteten Beobachtung.
      double pos      = StringToDouble(f[2 + need - 3]);
      double bars_n   = StringToDouble(f[2 + need - 2]);
      double dd_n     = StringToDouble(f[2 + need - 1]);

      float obs[];
      if(!RLBuildObservation(feat, n, row, RL_WINDOW, pos, bars_n, dd_n, obs))
      {
         uebersprungen++;
         continue;
      }

      double zeilen_max = 0.0;
      int zeilen_k = -1;
      for(int k = 0; k < need; k++)
      {
         double want = StringToDouble(f[2 + k]);
         double d = MathAbs((double)obs[k] - want);
         if(d > zeilen_max) { zeilen_max = d; zeilen_k = k; }
      }
      if(zeilen_max > max_abw)
      {
         max_abw = zeilen_max; max_at_row = row; max_at_k = zeilen_k;
      }
      if(zeilen_max > InpTolerance)
      {
         obs_fehler++;
         if(berichtet < InpMaxReport)
         {
            PrintFormat("Zeile %d: Beobachtung weicht um %.3e ab (Element %d, "
                        "Feature %s)", row, zeilen_max, zeilen_k,
                        (zeilen_k < RL_WINDOW * RL_FEATURE_COUNT)
                        ? RLFeatureNames[zeilen_k % RL_FEATURE_COUNT] : "Zustand");
            berichtet++;
         }
      }

      if(mit_modell)
      {
         float logits[];
         ArrayResize(logits, 3);
         if(OnnxRun(onnx, ONNX_NO_CONVERSION, obs, logits))
         {
            int best = 0;
            for(int k = 1; k < 3; k++) if(logits[k] > logits[best]) best = k;
            if(best != erwartete_aktion)
            {
               akt_fehler++;
               if(berichtet < InpMaxReport)
               {
                  PrintFormat("Zeile %d: Aktion %d statt %d "
                              "(Logits %.4f %.4f %.4f)", row, best,
                              erwartete_aktion, logits[0], logits[1], logits[2]);
                  berichtet++;
               }
            }
         }
      }
      geprueft++;
   }
   FileClose(fh);
   if(mit_modell) OnnxRelease(onnx);

   Print("--------------------------------------------------------------");
   PrintFormat("Geprueft              %d Referenzbars", geprueft);
   PrintFormat("Uebersprungen         %d (Vorlauf reicht nicht: RLBuildObservation "
               "verlangt %d Bars)", uebersprungen, RL_BARS_NEEDED);
   PrintFormat("Groesste Abweichung   %.3e bei Zeile %d, Element %d",
               max_abw, max_at_row, max_at_k);
   PrintFormat("Beobachtungen ausser Toleranz  %d", obs_fehler);
   if(mit_modell)
      PrintFormat("Abweichende Aktionen           %d", akt_fehler);
   Print("--------------------------------------------------------------");

   if(geprueft == 0)
      PrintFormat("ERGEBNIS: nichts geprueft. Entweder stimmen die Dateinamen "
                  "nicht, oder bars.csv hat weniger als %d Bars Vorlauf.",
                  RL_BARS_NEEDED);
   else if(uebersprungen > 0)
      // Keine Teilparitaet ausweisen. Uebersprungene Zeilen heissen, dass
      // bars.csv zu kurz ist; dann sagt der Test nichts ueber die Bars, auf
      // denen der EA spaeter handelt.
      PrintFormat("ERGEBNIS: Paritaet NICHT belegt. %d von %d Referenzbars "
                  "uebersprungen, weil der Vorlauf unter %d Bars liegt. "
                  "Die restlichen %d stimmen, aber das ist kein Nachweis.",
                  uebersprungen, geprueft + uebersprungen, RL_BARS_NEEDED,
                  geprueft);
   else if(obs_fehler == 0 && akt_fehler == 0)
      PrintFormat("ERGEBNIS: Paritaet bestaetigt. %d Bars, groesste Abweichung "
                  "%.3e, 0 abweichende Aktionen.", geprueft, max_abw);
   else
      PrintFormat("ERGEBNIS: Paritaet NICHT gegeben. %d Beobachtungen und %d "
                  "Aktionen weichen ab. Der EA darf so nicht laufen.",
                  obs_fehler, akt_fehler);
}
