#!/usr/bin/env bash
# Apply this repo's patch series (patches/*.patch) on top of the pinned GROMACS
# submodule. This is how the "fork" is kept: small, rebaseable patches instead
# of a full copy of the GROMACS history.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
shopt -s nullglob
PATCHES=("$ROOT"/patches/*.patch)
if [[ ${#PATCHES[@]} -eq 0 ]]; then echo "No patches to apply."; exit 0; fi

cd "$ROOT/gromacs"
git -c user.name=gromacs-macos -c user.email=noreply@localhost am --3way "${PATCHES[@]}"
echo "Applied ${#PATCHES[@]} patch(es)."
