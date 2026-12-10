//+------------------------------------------------------------------+
//| RLAgentEA.mq5                                                     |
//| Expert Advisor fuer eine als ONNX exportierte PPO-Policy.          |
//|                                                                   |
//| Ablauf je Bar, bewusst in dieser Reihenfolge:                      |
//|   1. Nur beim ERSTEN Tick einer neuen Bar handeln. Die Policy ist   |
//|      auf Bar-Schluesse trainiert; wer bei jedem Tick entscheidet,   |
//|      handelt mit einer Beobachtung, die das Training nie gesehen    |
//|      hat.                                                          |
//|   2. Features ueber die ABGESCHLOSSENEN Bars berechnen. Die laufende|
//|      Bar (Index 0 in MetaTrader) wird ausgelassen -- sie ist noch   |
//|      nicht fertig, und genau dieser Fehler erzeugt im Tester        |
//|      Gewinne, die live nicht entstehen.                            |
//|   3. Entscheidung aus den Logits, dann Positionsabgleich.          |
//|                                                                   |
//| Die Featureberechnung liegt in Include/RLFeatures.mqh und ist gegen |
//| die Python-Seite geprueft (docs/PARITY.md).                        |
//+------------------------------------------------------------------+
#property copyright "rl-mt5"
#property version   "1.00"
#property strict

#include <Trade/Trade.mqh>
#include "Include/RLFeatures.mqh"

//--- Eingaben -------------------------------------------------------
input group "Modell"
input string InpModelFile      = "H1_penalized_tickmill.onnx";  // ONNX in MQL5/Files
input ENUM_TIMEFRAMES InpTimeframe = PERIOD_CURRENT;            // Timeframe der Policy
input double InpMinLogitGap    = 0.0;      // Mindestabstand bester/zweitbester Logit

input group "Positionsgroesse"
input bool   InpUseRiskPercent = false;    // true: Risiko in %, false: festes Lot
input double InpLots           = 0.10;     // festes Lot
input double InpRiskPercent    = 1.0;      // Risiko je Trade in % des Kontos
input double InpRiskAtrMult    = 2.0;      // Stoppabstand in ATR fuer die Risikorechnung

input group "Schutzgrenzen"
input double InpMaxDrawdownPct = 35.0;     // Stopp bei diesem Rueckgang vom Hoechststand
input double InpMaxSpreadUsd   = 60.0;     // Kein Handel ueber diesem Spread
input int    InpMaxHoldingBars = 336;      // Zwangsschliessung nach so vielen Bars
input int    InpMinHoldingBars = -1;       // Mindesthaltedauer; -1 = Wert aus dem Training
input bool   InpCloseOnDdStop  = true;     // Bei Drawdown-Stopp Position schliessen

input group "Technik"
input ulong  InpMagic          = 777001;   // Magic Number
input int    InpSlippagePoints = 20;       // Erlaubte Abweichung in Points
input bool   InpVerbose        = true;     // Ausfuehrliche Protokollierung

input group "Zeitfeatures"
// hour_sin/cos und dow_sin/cos lesen die Oeffnungszeit der Bar. Trainiert
// wurde auf UTC (Binance-Index); MT5 liefert Serverzeit. Bei Tickmill sind
// das UTC+2 oder UTC+3, die vier Features waeren also um zwei bis drei
// Stunden verschoben. Siehe docs/PARITY.md.
input bool   InpTimeFeaturesUtc = true;    // Zeitfeatures auf UTC umrechnen
input int    InpServerUtcOffsetHours = -99; // Versatz Server-UTC in Stunden; -99 = messen

//--- Zustand --------------------------------------------------------
long      g_onnx = INVALID_HANDLE;
CTrade    g_trade;
datetime  g_last_bar_time = 0;
double    g_peak_equity   = 0.0;
bool      g_dd_stopped    = false;
int       g_bars_in_pos   = 0;
int       g_bars_needed   = 0;
long      g_tz_offset     = 0;   // Sekunden, die von rates[].time abgezogen werden

//+------------------------------------------------------------------+
int OnInit()
{
   if(RL_WINDOW <= 0 || RL_FEATURE_COUNT <= 0)
   {
      Print("RLScaler.mqh unvollstaendig: RL_WINDOW oder RL_FEATURE_COUNT fehlt.");
      return INIT_FAILED;
   }

   // Der Timeframe der Policy ist nicht verhandelbar: eine auf H1 trainierte
   // Policy auf M5 anzuwenden erzeugt Beobachtungen aus einer anderen
   // Verteilung. Lieber hier abbrechen als im Konto.
   ENUM_TIMEFRAMES want = (InpTimeframe == PERIOD_CURRENT) ? Period() : InpTimeframe;
   if(want != Period())
   {
      PrintFormat("EA laeuft auf %s, die Policy erwartet %s. Chart wechseln.",
                  EnumToString(Period()), EnumToString(want));
      return INIT_FAILED;
   }

   // Haltedauer-Grenzen gegen das Training pruefen. Sie sind keine
   // Bedienparameter: wer sie anders setzt, handelt eine andere Strategie als
   // die gemessene. Abweichungen werden deshalb genannt, nicht verschwiegen.
   if(InpMaxHoldingBars != RL_MAX_HOLDING)
      PrintFormat("WARNUNG: InpMaxHoldingBars=%d, trainiert wurde mit %d. "
                  "Die Beobachtung enthaelt die normierte Haltedauer, also "
                  "aendert das die Eingaben der Policy.",
                  InpMaxHoldingBars, RL_MAX_HOLDING);
   int min_halten_init = (InpMinHoldingBars >= 0) ? InpMinHoldingBars
                                                  : RL_MIN_HOLDING;
   if(min_halten_init != RL_MIN_HOLDING)
      PrintFormat("WARNUNG: Mindesthaltedauer %d Bars, trainiert wurde mit %d. "
                  "Niedriger heisst mehr Trades und mehr Kosten als im "
                  "Backtest gemessen.",
                  min_halten_init, RL_MIN_HOLDING);
   else
      PrintFormat("Haltedauer: mindestens %d, hoechstens %d Bars (wie trainiert).",
                  RL_MIN_HOLDING, RL_MAX_HOLDING);

   g_onnx = OnnxCreate(InpModelFile, ONNX_DEFAULT);
   if(g_onnx == INVALID_HANDLE)
   {
      PrintFormat("OnnxCreate(%s) fehlgeschlagen, Fehler %d. Liegt die Datei in "
                  "MQL5/Files? Enthaelt sie die Gewichte (keine .onnx.data)?",
                  InpModelFile, GetLastError());
      return INIT_FAILED;
   }

   const long in_shape[]  = {1, RL_WINDOW * RL_FEATURE_COUNT + 3};
   const long out_shape[] = {1, 3};
   if(!OnnxSetInputShape(g_onnx, 0, in_shape))
   {
      PrintFormat("OnnxSetInputShape fehlgeschlagen, Fehler %d. Erwartet wird "
                  "(1, %d).", GetLastError(), RL_WINDOW * RL_FEATURE_COUNT + 3);
      return INIT_FAILED;
   }
   if(!OnnxSetOutputShape(g_onnx, 0, out_shape))
   {
      PrintFormat("OnnxSetOutputShape fehlgeschlagen, Fehler %d.", GetLastError());
      return INIT_FAILED;
   }

   g_trade.SetExpertMagicNumber(InpMagic);
   g_trade.SetDeviationInPoints(InpSlippagePoints);
   g_trade.SetTypeFillingBySymbol(_Symbol);

   g_peak_equity = AccountInfoDouble(ACCOUNT_EQUITY);
   // Vorlauf: Indikator-Warmup (laengstes Fenster + Beobachtungsfenster)
   // plus EMA-Konvergenz, plus Reserve. Der EMA-Anteil ist nicht optional:
   // ohne ihn rechnet der EA den MACD auf einer kuerzeren Reihe als Python
   // und liefert eine andere Beobachtung, ohne dass es auffaellt.
   // Siehe docs/PARITY.md.
   g_bars_needed = RL_BARS_NEEDED + 16;

   // Zeitbasis der Zeitfeatures. Trainiert wurde auf UTC; rates[].time ist
   // Serverzeit. Der gemessene Versatz (TimeCurrent - TimeGMT) wird auf eine
   // halbe Stunde gerundet, weil Brokerversatz immer ein glattes Vielfaches
   // davon ist und TimeGMT um Sekunden schwanken kann.
   g_tz_offset = 0;
   if(InpTimeFeaturesUtc && RL_FEATURE_COUNT >= 20)
   {
      if(InpServerUtcOffsetHours != -99)
         g_tz_offset = (long)InpServerUtcOffsetHours * 3600;
      else
      {
         long roh = (long)TimeCurrent() - (long)TimeGMT();
         g_tz_offset = (long)MathRound((double)roh / 1800.0) * 1800;
         // Im Strategy Tester ist TimeGMT modelliert und kann 0 ergeben.
         // Das ist kein Fehler, aber es muss im Protokoll stehen: ein
         // Testlauf mit 0 Versatz misst dann Serverzeit, nicht UTC.
         if(MQLInfoInteger(MQL_TESTER) && g_tz_offset == 0)
            Print("WARNUNG: Zeitversatz im Tester als 0 gemessen. Falls der "
                  "Broker nicht auf UTC liegt, rechnen die Zeitfeatures mit "
                  "Serverzeit. InpServerUtcOffsetHours setzen.");
      }
      PrintFormat("Zeitfeatures: Versatz Server->UTC %d s (%.1f h)%s.",
                  (int)g_tz_offset, g_tz_offset / 3600.0,
                  InpServerUtcOffsetHours != -99 ? " (vorgegeben)" : " (gemessen)");
   }
   else if(RL_FEATURE_COUNT >= 20)
      Print("WARNUNG: Zeitfeatures rechnen mit Serverzeit. Weicht sie von "
            "UTC ab, sind hour_* und dow_* gegenueber dem Training verschoben.");

   PrintFormat("RLAgentEA bereit. Modell %s, Fenster %d x %d Features, "
               "Vorlauf %d Bars (Warmup %d + EMA-Konvergenz %d + 16), Magic %I64u.",
               InpModelFile, RL_WINDOW, RL_FEATURE_COUNT, g_bars_needed,
               RL_WARMUP_BARS, RL_EMA_WARMUP, InpMagic);
   return INIT_SUCCEEDED;
}

//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   if(g_onnx != INVALID_HANDLE) OnnxRelease(g_onnx);
}

//+------------------------------------------------------------------+
//| Nur der erste Tick einer neuen Bar loest eine Entscheidung aus.   |
//+------------------------------------------------------------------+
bool NewBar()
{
   datetime t = (datetime)SeriesInfoInteger(_Symbol, Period(), SERIES_LASTBAR_DATE);
   if(t == g_last_bar_time) return false;
   g_last_bar_time = t;
   return true;
}

//+------------------------------------------------------------------+
//| Aktuelle Nettoposition dieses EA in Lot. Positiv long, negativ    |
//| short. Beruecksichtigt nur Positionen mit der eigenen Magic.      |
//+------------------------------------------------------------------+
double CurrentPositionLots()
{
   double lots = 0.0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
      if((ulong)PositionGetInteger(POSITION_MAGIC) != InpMagic) continue;
      double v = PositionGetDouble(POSITION_VOLUME);
      lots += (PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY) ? v : -v;
   }
   return lots;
}

//+------------------------------------------------------------------+
//| Positionsgroesse. Bei Risiko in % wird der Stoppabstand aus dem   |
//| ATR geschaetzt und daraus das Lot abgeleitet.                     |
//+------------------------------------------------------------------+
double TargetLots(double atr_value)
{
   double lot;
   if(!InpUseRiskPercent)
   {
      lot = InpLots;
   }
   else
   {
      double equity = AccountInfoDouble(ACCOUNT_EQUITY);
      double risk   = equity * InpRiskPercent / 100.0;
      double dist   = atr_value * InpRiskAtrMult;
      double tv     = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);
      double ts     = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
      if(dist <= 0.0 || tv <= 0.0 || ts <= 0.0)
      {
         if(InpVerbose) Print("Risikorechnung nicht moeglich, nehme InpLots.");
         lot = InpLots;
      }
      else
      {
         // Verlust je Lot bei Stoppabstand dist.
         double loss_per_lot = (dist / ts) * tv;
         lot = (loss_per_lot > 0.0) ? risk / loss_per_lot : InpLots;
      }
   }

   double mn   = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double mx   = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   double step = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   if(step > 0.0) lot = MathFloor(lot / step + 1e-9) * step;
   if(lot < mn) lot = mn;
   if(lot > mx) lot = mx;
   return NormalizeDouble(lot, 2);
}

//+------------------------------------------------------------------+
//| Spread in Konto-Waehrung je Lot, zum Vergleich mit InpMaxSpreadUsd|
//+------------------------------------------------------------------+
double SpreadUsd()
{
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   return ask - bid;
}

//+------------------------------------------------------------------+
//| Alle eigenen Positionen schliessen.                               |
//+------------------------------------------------------------------+
void CloseAll(const string grund)
{
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
      if((ulong)PositionGetInteger(POSITION_MAGIC) != InpMagic) continue;
      if(!g_trade.PositionClose(ticket))
         PrintFormat("Schliessen von %I64u fehlgeschlagen: %d (%s)",
                     ticket, g_trade.ResultRetcode(), grund);
   }
   g_bars_in_pos = 0;
}

//+------------------------------------------------------------------+
void OnTick()
{
   // Drawdown-Grenze bei jedem Tick pruefen, nicht nur zur Bar: ein
   // Einbruch mitten in der Bar soll nicht bis zum Schluss warten.
   double equity = AccountInfoDouble(ACCOUNT_EQUITY);
   if(equity > g_peak_equity) g_peak_equity = equity;
   if(g_peak_equity > 0.0)
   {
      double dd = 1.0 - equity / g_peak_equity;
      if(!g_dd_stopped && dd >= InpMaxDrawdownPct / 100.0)
      {
         g_dd_stopped = true;
         PrintFormat("Drawdown-Stopp: %.2f %% vom Hoechststand (Grenze %.2f %%). "
                     "Kein weiterer Handel.", dd * 100.0, InpMaxDrawdownPct);
         if(InpCloseOnDdStop) CloseAll("Drawdown-Stopp");
      }
   }
   if(g_dd_stopped) return;

   if(!NewBar()) return;

   int verfuegbar = Bars(_Symbol, Period());
   if(verfuegbar < g_bars_needed)
   {
      if(InpVerbose)
         PrintFormat("Nur %d Bars, benoetigt werden %d. Kein Handel.",
                     verfuegbar, g_bars_needed);
      return;
   }

   // Reihen holen und auf aelteste-zuerst drehen, wie in Python.
   // Verschiebung 1: die laufende Bar wird ausgelassen.
   int n = MathMin(verfuegbar - 1, g_bars_needed);
   MqlRates rates[];
   ArraySetAsSeries(rates, true);
   int holte = CopyRates(_Symbol, Period(), 1, n, rates);
   if(holte < n)
   {
      PrintFormat("CopyRates lieferte %d von %d Bars. Kein Handel.", holte, n);
      return;
   }

   double o[], h[], l[], c[], v[];
   datetime t[];
   ArrayResize(o, holte); ArrayResize(h, holte); ArrayResize(l, holte);
   ArrayResize(c, holte); ArrayResize(v, holte); ArrayResize(t, holte);
   for(int i = 0; i < holte; i++)
   {
      int src = holte - 1 - i;        // rates[0] ist die jüngste
      o[i] = rates[src].open;
      h[i] = rates[src].high;
      l[i] = rates[src].low;
      c[i] = rates[src].close;
      v[i] = (double)rates[src].tick_volume;
      // Oeffnungszeit der Bar, auf die Zeitbasis des Trainings gebracht.
      t[i] = rates[src].time - g_tz_offset;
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

   double feat[];
   int warm = RLComputeFeatures(o, h, l, c, v, t, holte, p, feat);
   if(warm >= holte)
   {
      if(InpVerbose) Print("Features noch nicht vollstaendig. Kein Handel.");
      return;
   }

   double atr_series[];
   RLAtr(h, l, c, holte, p.atr, atr_series);
   double atr_now = atr_series[holte - 1];

   // Zustandswerte, genau wie env.py sie anhaengt.
   double pos_lots = CurrentPositionLots();
   double position = (pos_lots > 0.0) ? 1.0 : ((pos_lots < 0.0) ? -1.0 : 0.0);
   double bars_norm = (InpMaxHoldingBars > 0)
                      ? (double)g_bars_in_pos / (double)InpMaxHoldingBars : 0.0;
   if(bars_norm > 1.0) bars_norm = 1.0;
   double dd_now = (g_peak_equity > 0.0) ? 1.0 - equity / g_peak_equity : 0.0;
   double dd_norm = (InpMaxDrawdownPct > 0.0)
                    ? dd_now / (InpMaxDrawdownPct / 100.0) : 0.0;
   if(dd_norm > 1.0) dd_norm = 1.0;
   if(dd_norm < 0.0) dd_norm = 0.0;

   float obs[];
   if(!RLBuildObservation(feat, holte, holte - 1, RL_WINDOW,
                          position, bars_norm, dd_norm, obs))
   {
      if(InpVerbose) Print("Beobachtungsfenster unvollstaendig. Kein Handel.");
      return;
   }

   float logits[];
   ArrayResize(logits, 3);
   if(!OnnxRun(g_onnx, ONNX_NO_CONVERSION, obs, logits))
   {
      PrintFormat("OnnxRun fehlgeschlagen, Fehler %d.", GetLastError());
      return;
   }

   int best = 0;
   for(int k = 1; k < 3; k++) if(logits[k] > logits[best]) best = k;
   int zweit = (best == 0) ? 1 : 0;
   for(int k = 0; k < 3; k++)
      if(k != best && logits[k] > logits[zweit]) zweit = k;
   double abstand = logits[best] - logits[zweit];

   // Haltedauer zaehlen, bevor eine neue Entscheidung greift.
   if(pos_lots != 0.0) g_bars_in_pos++;
   else                g_bars_in_pos = 0;

   if(InpMaxHoldingBars > 0 && g_bars_in_pos >= InpMaxHoldingBars && pos_lots != 0.0)
   {
      PrintFormat("Haltedauer %d Bars erreicht, Position wird geschlossen.",
                  g_bars_in_pos);
      CloseAll("Haltedauer");
      return;
   }

   // Mindesthaltedauer. Reihenfolge wie in env.py: die Zwangsschliessung
   // ueber InpMaxHoldingBars hat Vorrang und ist oben schon abgehandelt;
   // erst danach bremst die Mindesthaltedauer einen Wechsel. Sie ist kein
   // Bedienkomfort, sondern Teil der trainierten Politik -- sie bremst die
   // Transaktionskosten, und ohne sie handelt der EA eine andere Strategie
   // als die, die gemessen wurde.
   int min_halten = (InpMinHoldingBars >= 0) ? InpMinHoldingBars : RL_MIN_HOLDING;
   if(min_halten > 0 && pos_lots != 0.0 && g_bars_in_pos < min_halten)
   {
      if(InpVerbose)
         PrintFormat("Mindesthaltedauer %d von %d Bars. Position bleibt.",
                     g_bars_in_pos, min_halten);
      return;
   }

   // Spread erst hier pruefen: eine bestehende Position darf auch bei
   // weitem Spread per Haltedauer oder Drawdown geschlossen werden.
   double spread = SpreadUsd();
   if(spread > InpMaxSpreadUsd)
   {
      if(InpVerbose)
         PrintFormat("Spread %.2f ueber Grenze %.2f. Keine neue Entscheidung.",
                     spread, InpMaxSpreadUsd);
      return;
   }

   if(InpMinLogitGap > 0.0 && abstand < InpMinLogitGap)
   {
      if(InpVerbose)
         PrintFormat("Logit-Abstand %.4f unter %.4f. Keine Aenderung.",
                     abstand, InpMinLogitGap);
      return;
   }

   // 0 short, 1 flat, 2 long -- Reihenfolge wie ACTION_TO_DIRECTION in env.py.
   double ziel_richtung = (best == 0) ? -1.0 : ((best == 2) ? 1.0 : 0.0);
   double ziel_lots = (ziel_richtung == 0.0) ? 0.0
                      : ziel_richtung * TargetLots(atr_now);

   if(InpVerbose)
      PrintFormat("Logits [%.4f %.4f %.4f] -> %s (Abstand %.4f)  "
                  "Position %.2f -> %.2f  ATR %.2f  Spread %.2f",
                  logits[0], logits[1], logits[2],
                  (best == 0 ? "short" : (best == 1 ? "flat" : "long")),
                  abstand, pos_lots, ziel_lots, atr_now, spread);

   // Positionsabgleich. Richtungswechsel wird als Schliessen und Eroeffnen
   // ausgefuehrt, damit auf Netting- und Hedging-Konten dasselbe passiert.
   bool gleiche_richtung = (pos_lots > 0.0 && ziel_lots > 0.0)
                           || (pos_lots < 0.0 && ziel_lots < 0.0);
   if(ziel_lots == 0.0)
   {
      if(pos_lots != 0.0) CloseAll("Signal flat");
      return;
   }
   if(pos_lots != 0.0 && !gleiche_richtung)
   {
      CloseAll("Richtungswechsel");
      pos_lots = 0.0;
   }
   if(pos_lots == 0.0)
   {
      bool ok = (ziel_lots > 0.0)
                ? g_trade.Buy(MathAbs(ziel_lots), _Symbol)
                : g_trade.Sell(MathAbs(ziel_lots), _Symbol);
      if(!ok)
         PrintFormat("Eroeffnen fehlgeschlagen: %d %s",
                     g_trade.ResultRetcode(), g_trade.ResultRetcodeDescription());
      else
         g_bars_in_pos = 0;
   }
   // Gleiche Richtung und Position vorhanden: nichts zu tun. Die Policy
   // kennt nur drei Zustaende, kein Aufstocken.
}
