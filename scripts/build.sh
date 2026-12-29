#!/usr/bin/env bash
# Configure, build and install GROMACS for macOS / Apple Silicon.
#
#   scripts/build.sh [--prefix DIR] [--jobs N] [--double] [--mpi] [--metal] [--opencl] [--tests]
#                    [--src DIR] [--build-dir DIR]
#
# --metal builds the gromacs-macos Metal GPU backend (non-bonded, PME, update and bonded on the GPU).
# --tests also builds the unit tests and runs the quick ones (GTest, not Slow or Integration).
# --src and --build-dir use another GROMACS source tree (default: the gromacs/ submodule)
# and build directory (default: build/gromacs-<variant>), as scripts/ci-gpu.sh does.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

PREFIX=""
JOBS="$(sysctl -n hw.ncpu)"
VARIANT="mixed"
EXTRA=()
RUN_TESTS=0
SRC=""
BUILD=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix) PREFIX="$2"; shift 2 ;;
    --jobs)   JOBS="$2"; shift 2 ;;
    --double) EXTRA+=(-DGMX_DOUBLE=ON); VARIANT="$VARIANT-double"; shift ;;
    --mpi)    EXTRA+=(-DGMX_MPI=ON -DGMX_THREAD_MPI=OFF
                      -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx); VARIANT="$VARIANT-mpi"; shift ;;
    --metal)  EXTRA+=(-DGMX_GPU=Metal -DGMX_GPU_FFT_LIBRARY=none); VARIANT="$VARIANT-metal"; shift ;;  # gromacs-macos Metal backend
    --opencl) EXTRA+=(-DGMX_GPU=OpenCL); VARIANT="$VARIANT-opencl"; shift ;;  # upstream, deprecated
    --src)    SRC="$2"; shift 2 ;;
    --build-dir) BUILD="$2"; shift 2 ;;
    --tests)  RUN_TESTS=1; EXTRA+=(-DGMX_BUILD_UNITTESTS=ON -DBUILD_TESTING=ON); shift ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

SRC="${SRC:-$ROOT/gromacs}"
[[ -f "$SRC/CMakeLists.txt" ]] || { echo "No GROMACS source in $SRC: run scripts/bootstrap.sh first." >&2; exit 1; }

# Each variant installs into its own prefix unless --prefix is given:
# install/ for the default CPU build, install-<variant>/ otherwise (e.g. install-metal/).
if [[ -z "$PREFIX" ]]; then
  SUFFIX="${VARIANT#mixed}"
  PREFIX="$ROOT/install${SUFFIX}"
fi

BREW="$(brew --prefix)"
OMP="$(brew --prefix libomp)"
BUILD="${BUILD:-$ROOT/build/gromacs-$VARIANT}"

# Apple clang supports OpenMP only through -Xpreprocessor plus Homebrew's libomp.
cmake -G Ninja -S "$SRC" -B "$BUILD" \
  -C "$ROOT/cmake/macos-arm64.cmake" \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DCMAKE_PREFIX_PATH="$BREW" \
  -DOpenMP_C_FLAGS="-Xpreprocessor -fopenmp -I$OMP/include" \
  -DOpenMP_CXX_FLAGS="-Xpreprocessor -fopenmp -I$OMP/include" \
  -DOpenMP_C_LIB_NAMES=omp -DOpenMP_CXX_LIB_NAMES=omp \
  -DOpenMP_omp_LIBRARY="$OMP/lib/libomp.dylib" \
  ${EXTRA[@]+"${EXTRA[@]}"}

cmake --build "$BUILD" -j "$JOBS"
if [[ "$RUN_TESTS" == "1" ]]; then
  cmake --build "$BUILD" -j "$JOBS" --target tests
  (cd "$BUILD" && ctest -j "$JOBS" --output-on-failure -L GTest -LE "Slow|Integration")
fi
cmake --install "$BUILD"

echo
echo "Installed to $PREFIX. Load it with:"
echo "  source \"$PREFIX/bin/GMXRC\""
