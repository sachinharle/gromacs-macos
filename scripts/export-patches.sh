#!/usr/bin/env bash
# Write the commits you made inside gromacs/ (on top of the pinned release tag)
# back out to patches/ as a numbered series.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BASE="$(git -C "$ROOT" ls-tree HEAD gromacs | awk '{print $3}')"
rm -f "$ROOT"/patches/*.patch
git -C "$ROOT/gromacs" format-patch --no-signature -o "$ROOT/patches" "$BASE..HEAD"
ls "$ROOT/patches"
