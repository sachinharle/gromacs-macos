#!/usr/bin/env bash
# Install build prerequisites on macOS and fetch the pinned GROMACS sources.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

[[ "$(uname -s)" == "Darwin" ]] || { echo "This kit targets macOS." >&2; exit 1; }
xcode-select -p >/dev/null 2>&1 || { echo "Install the Xcode command line tools: xcode-select --install" >&2; exit 1; }
command -v brew >/dev/null || { echo "Homebrew is required: https://brew.sh" >&2; exit 1; }

brew install cmake ninja libomp fftw hwloc
if [[ "${WITH_MPI:-0}" == "1" ]]; then brew install open-mpi; fi

git -C "$ROOT" submodule update --init --depth 1 gromacs
"$ROOT/scripts/apply-patches.sh"
echo "Ready. Next: scripts/build.sh"
