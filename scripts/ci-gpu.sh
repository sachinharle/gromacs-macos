#!/usr/bin/env bash
# One full CI pass on a Mac with an Apple GPU: what the self-hosted runner job
# in .github/workflows/gpu.yml runs, and the same pass by hand.
#
#   scripts/ci-gpu.sh [--root DIR] [--jobs N]
#
# 1. checks the host: Apple Silicon, a real Metal GPU (not a VM's paravirtual
#    one), and the build tools;
# 2. applies patches/*.patch to the pinned GROMACS commit in a scratch worktree
#    and syncs the result into DIR/src, rewriting only files whose content
#    changed, so the next build is incremental;
# 3. builds the standalone Metal backend (metal/) and runs its tests;
# 4. builds GROMACS with GMX_GPU=Metal and its tests, and runs all of them;
# 5. runs scripts/validate-metal.sh against that build, in a fresh directory.
#
# A missing GPU is a failure here, not a skip. DIR defaults to $GMX_CI_ROOT, or
# ~/Library/Caches/gromacs-macos-ci; it keeps the source, build and validation
# output between runs. Only one run at a time may use a DIR.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CI_ROOT="${GMX_CI_ROOT:-$HOME/Library/Caches/gromacs-macos-ci}"
JOBS="$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.ncpu)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --root) CI_ROOT="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

# On GitHub, each step is a collapsible group in the log.
GROUP_OPEN=0
step() {
  if [[ -n "${GITHUB_ACTIONS:-}" ]]; then
    (( GROUP_OPEN )) && echo "::endgroup::"
    echo "::group::$*"; GROUP_OPEN=1
  else
    echo; echo "=== $* ($(date +%H:%M:%S))"
  fi
}
fail() {
  (( GROUP_OPEN )) && echo "::endgroup::"
  if [[ -n "${GITHUB_ACTIONS:-}" ]]; then echo "::error::$*"; else echo "FAILED: $*" >&2; fi
  exit 1
}

mkdir -p "$CI_ROOT"
CI_ROOT="$(cd "$CI_ROOT" && pwd)"
SRC="$CI_ROOT/src"
BUILD="$CI_ROOT/build/gromacs-mixed-metal"
VALIDATE="$CI_ROOT/validate"

# --- one run at a time per CI_ROOT; a lock left by a run that died is taken over
LOCK="$CI_ROOT/lock"
if ! mkdir "$LOCK" 2>/dev/null; then
  other="$(cat "$LOCK/pid" 2>/dev/null || true)"
  if [[ -n "$other" ]] && kill -0 "$other" 2>/dev/null; then
    fail "another ci-gpu.sh run (pid $other) is using $CI_ROOT"
  fi
  echo "Taking over a stale lock from pid ${other:-unknown}."
fi
echo $$ > "$LOCK/pid"
WT=""
cleanup() {
  [[ -n "$WT" ]] && git -C "$ROOT/gromacs" worktree remove --force "$WT" >/dev/null 2>&1 || true
  git -C "$ROOT/gromacs" worktree prune >/dev/null 2>&1 || true
  rm -rf "$LOCK"
}
trap cleanup EXIT

# --- 1. host -------------------------------------------------------------------
step "Host"
[[ "$(uname -m)" == arm64 ]] || fail "needs an Apple Silicon Mac, not $(uname -m)"
GPU="$(system_profiler SPDisplaysDataType 2>/dev/null | awk -F': ' '/Chipset Model/ { print $2; exit }')"
echo "GPU: ${GPU:-none found}"
[[ -n "$GPU" && "$GPU" != *Paravirtual* ]] || fail "no Apple GPU (found: ${GPU:-none}); this job needs real Metal hardware"
for tool in git cmake ninja brew rsync; do
  command -v "$tool" >/dev/null || fail "$tool not found (see docs/ci-self-hosted.md)"
done
for formula in libomp fftw; do
  brew --prefix --installed "$formula" >/dev/null 2>&1 || fail "Homebrew $formula is not installed: brew install $formula"
done
echo "macOS $(sw_vers -productVersion), $(sysctl -n machdep.cpu.brand_string), $JOBS build jobs"
echo "CI root: $CI_ROOT"

# --- 2. source: pinned GROMACS + patches -----------------------------------------
step "Source"
PIN="$(git -C "$ROOT" ls-tree HEAD gromacs | awk '{ print $3 }')"
[[ -n "$PIN" ]] || fail "no gromacs submodule in $ROOT"
git -C "$ROOT/gromacs" cat-file -e "$PIN^{commit}" 2>/dev/null \
  || fail "GROMACS commit $PIN is not in gromacs/: git submodule update --init"
mkdir -p "$CI_ROOT/tmp"
WT="$(mktemp -d "$CI_ROOT/tmp/src.XXXXXX")"
rmdir "$WT"
git -C "$ROOT/gromacs" worktree add -q --detach "$WT" "$PIN"
shopt -s nullglob
PATCHES=("$ROOT"/patches/*.patch)
shopt -u nullglob
if (( ${#PATCHES[@]} )); then
  git -C "$WT" -c user.name=gromacs-macos-ci -c user.email=noreply@localhost am -q "${PATCHES[@]}" \
    || fail "the patch series does not apply to GROMACS $PIN"
fi
echo "GROMACS $PIN + ${#PATCHES[@]} patches"
# Compare contents (--checksum) and do not copy times (no -t): a fresh worktree gives
# every file a new time, so copying times would make ninja rebuild everything. This
# way unchanged files keep their old times and changed ones get the current time.
mkdir -p "$SRC"
changed="$(rsync -rlp --checksum --delete --exclude=.git --out-format='%n' "$WT/" "$SRC/" | grep -cv '/$' || true)"
echo "$changed source files changed since the last run"
git -C "$ROOT/gromacs" worktree remove --force "$WT"; WT=""

# --- 3. standalone Metal backend ------------------------------------------------
step "Standalone Metal backend (metal/)"
# Configure once: its configure step rewrites the embedded kernel sources, which
# would relink everything; ninja re-runs cmake itself when a CMake file changes.
# A build configured from another checkout (scripts/gpu-status.sh uses its own)
# would look for its sources there, so it is started afresh.
if [[ -f "$CI_ROOT/build/metal/CMakeCache.txt" ]] \
   && ! grep -qxF "CMAKE_HOME_DIRECTORY:INTERNAL=$ROOT/metal" "$CI_ROOT/build/metal/CMakeCache.txt"; then
  echo "metal/ build was configured from another folder; reconfiguring it"
  rm -rf "$CI_ROOT/build/metal"
fi
if [[ ! -f "$CI_ROOT/build/metal/build.ninja" ]]; then
  cmake -G Ninja -S "$ROOT/metal" -B "$CI_ROOT/build/metal" -DCMAKE_BUILD_TYPE=Release > "$CI_ROOT/metal-configure.log" \
    || { tail -30 "$CI_ROOT/metal-configure.log"; fail "configuring metal/ failed"; }
fi
cmake --build "$CI_ROOT/build/metal" -j "$JOBS" || fail "building metal/ failed"
ctest --test-dir "$CI_ROOT/build/metal" --output-on-failure || fail "metal/ tests failed"

# --- 4. GROMACS, Metal build, all tests -----------------------------------------
step "GROMACS Metal: build"
"$ROOT/scripts/build.sh" --metal --src "$SRC" --build-dir "$BUILD" --prefix "$CI_ROOT/install-metal" --jobs "$JOBS" \
  > "$CI_ROOT/build.log" 2>&1 || { grep -E "error|FAILED" "$CI_ROOT/build.log" | head -40; tail -20 "$CI_ROOT/build.log"; fail "the GROMACS Metal build failed (see $CI_ROOT/build.log)"; }
tail -3 "$CI_ROOT/build.log"
"$BUILD/bin/gmx" --version 2>/dev/null | grep -E "GPU support|NBNxM|GPU FFT"

step "GROMACS Metal: tests"
cmake --build "$BUILD" -j "$JOBS" --target tests > "$CI_ROOT/build-tests.log" 2>&1 \
  || { grep -E "error|FAILED" "$CI_ROOT/build-tests.log" | head -40; fail "building the tests failed"; }
ctest --test-dir "$BUILD" -j 4 --output-on-failure || fail "GROMACS tests failed"

# --- 5. validation on the GPU ------------------------------------------------------
step "GROMACS Metal: validate against the CPU path"
rm -rf "$VALIDATE"; mkdir -p "$VALIDATE"
code=0
"$ROOT/scripts/validate-metal.sh" --metal-gmx "$BUILD/bin/gmx" --cpu-gmx "$BUILD/bin/gmx" --workdir "$VALIDATE" \
  | tee "$CI_ROOT/validate.log" || code=$?
case "$code" in
  0) ;;
  77) fail "validate-metal.sh found no compatible Metal GPU" ;;
  *) fail "validate-metal.sh failed (exit $code; output in $VALIDATE)" ;;
esac
if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
  { echo "### Metal GPU validation ($GPU)"; echo '```'; cat "$CI_ROOT/validate.log"; echo '```'; } >> "$GITHUB_STEP_SUMMARY"
fi
(( GROUP_OPEN )) && echo "::endgroup::"
echo "All Metal GPU checks passed."
