#!/usr/bin/env bash
# Uebersetzt RLFeatures.mqh (ueber transpile.py) samt einem RLScaler.mqh
# zu einem ausfuehrbaren Programm.
#
#   build.sh <RLScaler.mqh> <ausgabeverzeichnis> [RLFeatures.mqh]
#
# Der dritte Parameter erlaubt es, eine abgewandelte Quelle zu uebersetzen --
# die Mutationsprobe in tests/test_mql5_compiled.py nutzt das, um zu zeigen,
# dass der Vergleich falsche Formeln findet.
#
# -ffp-contract=off verhindert, dass g++ Multiplikation und Addition zu einer
# FMA-Operation verschmilzt. Das aendert das letzte Bit und waere ein
# Unterschied, den nicht der MQL5-Code verursacht, sondern der Compiler.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SCALER="${1:?RLScaler.mqh fehlt}"
OUT="${2:?Ausgabeverzeichnis fehlt}"
SRC="${3:-$ROOT/mql5/Include/RLFeatures.mqh}"
mkdir -p "$OUT"

python3 "$HERE/transpile.py" "$SRC" "$OUT/RLFeatures.inc" --report
python3 "$HERE/transpile.py" "$SCALER" "$OUT/RLScaler.inc"
cp "$HERE/mql5_shim.h" "$OUT/"
g++ -std=c++17 -O0 -ffp-contract=off -I"$OUT" -I"$HERE" \
    -o "$OUT/rlfeatures" "$HERE/main.cpp"
g++ -std=c++17 -O0 -ffp-contract=off -I"$OUT" -I"$HERE" \
    -o "$OUT/rlparity" "$HERE/parity_main.cpp"
echo "gebaut: $OUT/rlfeatures $OUT/rlparity"
