# Initial CMake cache for building upstream GROMACS natively on Apple Silicon.
# Used as:  cmake -C cmake/macos-arm64.cmake -S gromacs -B build/...
# scripts/build.sh adds the Homebrew-dependent paths (libomp, fftw) on top.

set(CMAKE_BUILD_TYPE        "Release"         CACHE STRING "")
set(CMAKE_OSX_ARCHITECTURES "arm64"           CACHE STRING "")

# CPU: Apple M-series cores implement ARMv8.x with 128-bit NEON/ASIMD (no SVE).
set(GMX_SIMD                "ARM_NEON_ASIMD"  CACHE STRING "")

# FFT: Homebrew FFTW (single precision, NEON-enabled build).
set(GMX_FFT_LIBRARY         "fftw3"           CACHE STRING "")
set(GMX_BUILD_OWN_FFTW      OFF               CACHE BOOL   "")

# Parallelism: thread-MPI + OpenMP (libomp) on a single Mac.
set(GMX_THREAD_MPI          ON                CACHE BOOL   "")
set(GMX_OPENMP              ON                CACHE BOOL   "")

# GPU: off by default. Apple has deprecated OpenCL; the Metal backend lives in
# ../metal and is not wired into GROMACS yet (see docs/metal-backend.md).
set(GMX_GPU                 "OFF"             CACHE STRING "")

# BLAS/LAPACK: GROMACS finds Apple Accelerate on its own via FindBLAS.

set(GMX_DEFAULT_SUFFIX      ON                CACHE BOOL   "")
