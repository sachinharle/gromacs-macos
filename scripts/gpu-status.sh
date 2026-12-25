#!/usr/bin/env bash
# Run the Metal GPU checks on this Mac for one pushed commit, and post the
# result to GitHub as a commit status, so its pull request shows a
# "metal-gpu (local)" check. No runner and no repository settings are needed.
#
#   scripts/gpu-status.sh [--pr N | --commit REF] [--root DIR] [--dry-run]
#
# --pr N        check the head commit of pull request N (the default: the pull
#               request of the current branch)
# --commit REF  check REF (a branch, tag or SHA), which must be pushed
# --root DIR    ci-gpu.sh's cache folder (default: $GMX_CI_ROOT, or
#               ~/Library/Caches/gromacs-macos-ci)
# --dry-run     run the checks but post nothing
#
# The commit is checked out in a scratch worktree, so the checks run on exactly
# what was pushed, not on this checkout's own files. scripts/ci-gpu.sh from
# that commit does the work: the patch series applied to the pinned GROMACS
# commit, the standalone metal/ tests, the GROMACS Metal build and its tests,
# and validate-metal.sh. The status is "pending" while it runs, then "success"
# or "failure"; the full log stays in DIR/logs/. It needs gh, signed in with
# access to the repository. Pull requests from forks are refused: their code
# would run on this Mac.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CI_ROOT="${GMX_CI_ROOT:-$HOME/Library/Caches/gromacs-macos-ci}"
CONTEXT="metal-gpu (local)"
PR="" REF="" DRY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pr) PR="$2"; shift 2 ;;
    --commit) REF="$2"; shift 2 ;;
    --root) CI_ROOT="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,23p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$PR" && -n "$REF" ]] && { echo "give --pr or --commit, not both" >&2; exit 2; }
command -v gh >/dev/null || { echo "gh (GitHub CLI) not found" >&2; exit 1; }

cd "$ROOT"
REPO="$(gh repo view --json nameWithOwner -q .nameWithOwner)"
git fetch -q origin

if [[ -n "$REF" ]]; then
  SHA="$(git rev-parse --verify "$REF^{commit}")"
  # A status can only be posted on a commit GitHub has.
  gh api "repos/$REPO/commits/$SHA" -q .sha >/dev/null 2>&1 \
    || { echo "commit $SHA is not on GitHub; push it first" >&2; exit 1; }
  WHAT="commit ${SHA:0:12}"
else
  # No --pr: the pull request of the current branch.
  info="$(gh pr view ${PR:+"$PR"} --json number,headRefOid,isCrossRepository \
            -q '"\(.number) \(.headRefOid) \(.isCrossRepository)"')" \
    || { echo "no pull request found${PR:+ with number $PR}" >&2; exit 1; }
  read -r PR SHA cross <<< "$info"
  [[ "$cross" == false ]] || { echo "pull request #$PR comes from a fork; not running its code here" >&2; exit 1; }
  git cat-file -e "$SHA^{commit}" 2>/dev/null || git fetch -q origin "pull/$PR/head"
  WHAT="pull request #$PR, commit ${SHA:0:12}"
fi

post() { # state description
  local desc="${2:0:140}"
  echo "status: $1 - $desc"
  (( DRY )) && return 0
  gh api -X POST "repos/$REPO/statuses/$SHA" -f state="$1" -f context="$CONTEXT" \
    -f description="$desc" >/dev/null
}

mkdir -p "$CI_ROOT/logs"
CI_ROOT="$(cd "$CI_ROOT" && pwd)"
LOG="$CI_ROOT/logs/${SHA:0:12}.log"
# ci-gpu.sh allows one run per cache folder; check before touching the checkout.
other="$(cat "$CI_ROOT/lock/pid" 2>/dev/null || true)"
if [[ -n "$other" ]] && kill -0 "$other" 2>/dev/null; then
  echo "another ci-gpu.sh run (pid $other) is using $CI_ROOT" >&2; exit 1
fi
# Always the same folder: the standalone metal/ build remembers the source
# folder it was configured from, so a new folder each run would break it.
WT="$CI_ROOT/commit"
git -C "$ROOT" worktree remove --force "$WT" >/dev/null 2>&1 || rm -rf "$WT"
git -C "$ROOT" worktree prune
cleanup() {
  git -C "$ROOT" worktree remove --force "$WT" >/dev/null 2>&1 || true
  git -C "$ROOT" worktree prune >/dev/null 2>&1 || true
}
trap cleanup EXIT

git -C "$ROOT" worktree add -q --detach "$WT" "$SHA"
[[ -x "$WT/scripts/ci-gpu.sh" ]] \
  || { echo "commit ${SHA:0:12} has no scripts/ci-gpu.sh (added in phase 16)" >&2; exit 1; }
# ci-gpu.sh reads the pinned GROMACS commit from the submodule's git objects;
# the scratch worktree has an empty submodule folder, so point it at this one.
rmdir "$WT/gromacs"
ln -s "$ROOT/gromacs" "$WT/gromacs"
# A metal/ build configured from another folder (an older run of this script,
# or ci-gpu.sh run by hand) would look for its sources there: start it afresh.
cache="$CI_ROOT/build/metal/CMakeCache.txt"
if [[ -f "$cache" ]] && ! grep -qxF "CMAKE_HOME_DIRECTORY:INTERNAL=$WT/metal" "$cache"; then
  echo "metal/ build was configured from another folder; reconfiguring it"
  rm -rf "$CI_ROOT/build/metal"
fi

CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'this Mac')"
echo "Checking $WHAT on $CHIP; log: $LOG"
post pending "running on $CHIP"
# Interrupted (Ctrl-C, or the Mac going to sleep and the shell being killed):
# don't leave the check pending for ever.
trap 'post error "interrupted on $CHIP"; exit 130' INT TERM HUP
start=$SECONDS
if "$WT/scripts/ci-gpu.sh" --root "$CI_ROOT" > "$LOG" 2>&1; then
  mins=$(( (SECONDS - start + 30) / 60 ))
  tail -1 "$LOG"
  post success "tests and validation passed on $CHIP (${mins} min)"
else
  # ci-gpu.sh's own reason is its last FAILED: line (ninja prints some too).
  reason="$(grep '^FAILED: ' "$LOG" | tail -1 | sed 's/^FAILED: //' || true)"
  tail -20 "$LOG"
  post failure "${reason:-ci-gpu.sh failed} ($CHIP)"
  exit 1
fi
