#!/usr/bin/env bash
# Quick CPU benchmark of an installed build, using GROMACS' built-in synthetic
# nonbonded benchmark (no input files needed).
#
#   scripts/bench.sh [--prefix DIR] [--size N] [--threads N]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PREFIX="$ROOT/install"; SIZE=4; THREADS="$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.ncpu)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix) PREFIX="$2"; shift 2 ;;
    --size) SIZE="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

GMX="$PREFIX/bin/gmx"
[[ -x "$GMX" ]] || { echo "No gmx in $PREFIX/bin; run scripts/build.sh first." >&2; exit 1; }
echo "== $(sysctl -n machdep.cpu.brand_string), $THREADS performance threads"
for coul in ewald reaction-field; do
  "$GMX" nonbonded-benchmark -quiet -size "$SIZE" -nt "$THREADS" -coulomb "$coul" -iter 50
done
