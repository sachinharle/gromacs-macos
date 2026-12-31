#!/usr/bin/env bash
# Run the GROMACS regression tests (the separate regressiontests package)
# against a Metal build, in the passes that put each GPU path to work.
#
#   scripts/regressiontests.sh [--build DIR] [--tests DIR | --download]
#                              [--workdir DIR] [--only REGEX]
#
#   --build DIR   build tree whose bin/gmx is tested
#                 (default: build/gromacs-mixed-metal)
#   --tests DIR   an unpacked regressiontests-<version> directory
#   --download    fetch regressiontests-<version>.tar.gz (about 17 MB) from
#                 ftp.gromacs.org into the work directory and check its MD5
#                 against the one the GROMACS sources record
#   --workdir DIR where each pass gets its own copy of the tests
#                 (default: ./regressiontests-runs; must not exist yet)
#   --only REGEX  run only the complex/ tests whose name matches
#
# Passes (gmxtest.pl reruns every test that ran a task on the GPU with that
# task on the CPU, so each pass also checks the CPU paths):
#   default        complex/ and essentialdynamics/ with mdrun's own choices
#   reprod         -nb gpu -reprod (the order-independent Metal kernels)
#   ranks4         -nt 4 -npme 1 (domain decomposition, a separate PME rank)
#   fep            the free-energy tests with -nbfe gpu
#   fep-reprod     the same with -nb gpu -nbfe gpu -reprod
# Exits non-zero if any pass fails; DIR/summary.txt has one line per pass.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/build/gromacs-mixed-metal"
TESTS="" DOWNLOAD=0 WORK="$PWD/regressiontests-runs" ONLY=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --build) BUILD="$2"; shift 2 ;;
    --tests) TESTS="$2"; shift 2 ;;
    --download) DOWNLOAD=1; shift ;;
    --workdir) WORK="$2"; shift 2 ;;
    --only) ONLY="$2"; shift 2 ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
[[ -x "$BUILD/bin/gmx" ]] || { echo "no gmx in $BUILD/bin" >&2; exit 1; }
BUILD="$(cd "$BUILD" && pwd)"
[[ -e "$WORK" ]] && { echo "$WORK exists; pass a new --workdir" >&2; exit 1; }
mkdir -p "$WORK"; WORK="$(cd "$WORK" && pwd)"

VI="$ROOT/gromacs/cmake/gmxVersionInfo.cmake"
VERSION="$(sed -n 's/^project(Gromacs VERSION \([0-9.]*\).*/\1/p' "$ROOT/gromacs/CMakeLists.txt")"
MD5="$(sed -n 's/^set(REGRESSIONTEST_MD5SUM "\([0-9a-f]*\)".*/\1/p' "$VI")"
if [[ -z "$TESTS" ]]; then
  (( DOWNLOAD )) || { echo "pass --tests DIR, or --download to fetch regressiontests-$VERSION" >&2; exit 1; }
  mkdir "$WORK/download"
  tarball="$WORK/download/regressiontests-$VERSION.tar.gz"
  curl -fsSL --max-time 600 -o "$tarball" "https://ftp.gromacs.org/regressiontests/regressiontests-$VERSION.tar.gz"
  got="$(md5 -q "$tarball" 2>/dev/null || md5sum "$tarball" | cut -d' ' -f1)"
  [[ "$got" == "$MD5" ]] || { echo "MD5 mismatch: got $got, GROMACS expects $MD5" >&2; exit 1; }
  tar -xzf "$tarball" -C "$WORK/download"
  TESTS="$WORK/download/regressiontests-$VERSION"
fi
[[ -f "$TESTS/gmxtest.pl" ]] || { echo "no gmxtest.pl in $TESTS" >&2; exit 1; }
TESTS="$(cd "$TESTS" && pwd)"

export PATH="$BUILD/bin:$PATH" GMX_MAXBACKUP=-1
FAILED=0
pass() { # name subtest gmxtest-args...
  local name="$1" sub="$2"; shift 2
  cp -R "$TESTS" "$WORK/$name"
  local code=0 t0=$SECONDS
  (cd "$WORK/$name" && perl gmxtest.pl "$sub" "$@" -crosscompile -noverbose -nosuffix) > "$WORK/$name-$sub.log" 2>&1 || code=$?
  local result; result="$(grep -E "tests? (PASSED|FAILED)" "$WORK/$name-$sub.log" | tail -1)"
  local gpu; gpu="$(grep -l "PP tasks will do" "$WORK/$name/$sub"/*/md.log 2>/dev/null | wc -l | tr -d ' ')"
  printf '%-11s %-18s %s (%s tests used the GPU, %ds)\n' "$name" "$sub" "${result:-no result, exit $code}" "$gpu" $((SECONDS - t0)) | tee -a "$WORK/summary.txt"
  (( code == 0 )) || FAILED=1
}
# Tests that GROMACS marks no-nb-gpu-support get "-nb cpu" from gmxtest.pl,
# which clashes with an -nb in -mdparam, so the -nb gpu passes skip them.
gpuonly="^(?!($(cd "$TESTS/complex" && for d in */; do if [[ -f "$d/no-nb-gpu-support" ]]; then printf '%s|' "${d%/}"; fi; done | sed 's/|$//; s/+/\\+/g'))\$)"
only=(); [[ -n "$ONLY" ]] && only=(-only "$ONLY")
fep="^nbnxn-free-energy"; [[ -n "$ONLY" ]] && fep="$ONLY"

pass default complex ${only[@]+"${only[@]}"}
[[ -z "$ONLY" ]] && pass default essentialdynamics
pass reprod complex -only "${ONLY:-$gpuonly}" -mdparam "-nb gpu -reprod"
pass ranks4 complex ${only[@]+"${only[@]}"} -nt 4 -npme 1
pass fep complex -only "$fep" -mdparam "-nbfe gpu"
pass fep-reprod complex -only "$fep" -mdparam "-nb gpu -nbfe gpu -reprod"
exit $FAILED
