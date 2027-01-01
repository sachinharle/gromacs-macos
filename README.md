# gromacs-macos

GROMACS, native on the Mac: a build kit for Apple Silicon, plus a **Metal GPU
backend** being developed against upstream GROMACS.

| Part | What it is | State |
|---|---|---|
| **Build kit** (`scripts/`, `cmake/`) | Builds upstream GROMACS for Apple Silicon: ARM NEON SIMD kernels, OpenMP through Homebrew's libomp, FFTW, Accelerate, thread-MPI or Open MPI | works |
| **Metal backend** (`patches/`, `metal/`) | A GPU backend for Apple GPUs: `GMX_GPU=Metal` | phase 27: non-bonded, PME, update and constraints (`-update gpu`, the default), bonded interactions (`-bonded gpu`) and free-energy perturbed pairs (`-nbfe gpu`) on the GPU; phase 5 made the GPU step 16% faster at 97k atoms and 42% at 12k, phase 8 made the FFT up to 3× faster on grids with a factor 11 or 13, phases 10–13 added bitwise-reproducible runs (`-reprod`) with every GPU task, free-energy pairs included, at 0.82–0.98× the speed of the default float kernels, and phase 15 made them up to 1.10× faster; phase 17 copies to and from pinned host memory without staging buffers, 1.02–1.27× faster; phase 18 batches clears and copies with the next kernel, 1.13–1.30× faster with update on the GPU; phase 20 makes host waits spin on completion events, so the host resumes 33–41 µs after the GPU finishes instead of 57–74 µs; phase 21 makes waits between queues rely only on documented Metal ordering; phase 22 turns GPU timings off by default (`GMX_ENABLE_GPU_TIMING=1` turns them on), 1.06–1.13× faster with update on the GPU; phase 23 makes a stuck GPU stop mdrun with an error after 60 s (`GMX_METAL_WAIT_TIMEOUT_S`) instead of hanging; phase 24 sums the half-step kinetic energy while the GPU computes the next step's forces, 1.07–1.19× faster with update on the GPU; phase 25 checked 1 ns NVE and NPT runs against the CPU and 10 ns NPT runs on the GPU, for water and lysozyme: the averages agree and the GPU conserves energy at least as well (`scripts/long-runs.sh`); phase 26 passes the GROMACS regression tests on the GPU, also with `-reprod`, 4 ranks and `-nbfe gpu`, and lets `-nbfe gpu` follow a changing λ (`scripts/regressiontests.sh`); phase 27 also overlaps the global communication step with the next step's GPU work, 1.05–1.09× faster from 12k atoms up; phase 14 validated runs with several thread-MPI ranks (domain decomposition, a separate PME rank), which also repeat under `-reprod`, though one rank, mdrun's default, is fastest on one GPU; the full GROMACS unit and integration test suite passes on the GPU |
| **Fork** (`gromacs/` + `patches/`) | Upstream GROMACS pinned as a submodule (**v2026.4**), with this project's changes kept as a rebaseable patch series | 9 patches (the Metal backend) |

## Quick start (CPU build)

```bash
git clone --recurse-submodules --shallow-submodules https://github.com/<you>/gromacs-macos
cd gromacs-macos
scripts/bootstrap.sh          # Homebrew deps + GROMACS sources
scripts/build.sh              # configure, build, install to ./install
source install/bin/GMXRC
gmx --version
scripts/bench.sh              # synthetic nonbonded benchmark
```

`scripts/build.sh` options:

| Flag | Effect |
|---|---|
| `--prefix DIR` | install location (default `./install`, or `./install-<variant>` for `--metal`, `--double`, …) |
| `--jobs N` | parallel build jobs |
| `--double` | double-precision build |
| `--mpi` | real MPI (Open MPI, `WITH_MPI=1 scripts/bootstrap.sh`) instead of thread-MPI |
| `--metal` | the Metal GPU backend (installs to `./install-metal`) |
| `--opencl` | GROMACS' OpenCL GPU path; experimental, Apple has deprecated OpenCL |
| `--tests` | build and run GROMACS' fast unit tests |
| `--src DIR`, `--build-dir DIR` | another GROMACS source tree and build directory |

Requirements: macOS on Apple Silicon, Xcode command line tools, Homebrew.

## Metal backend

Inside GROMACS:

```bash
scripts/bootstrap.sh          # applies patches/ onto gromacs/
scripts/build.sh --metal      # GMX_GPU=Metal, installs to ./install-metal
install-metal/bin/gmx mdrun -s topol.tpr -nb gpu -pme gpu -update gpu
scripts/validate-metal.sh     # every GPU kernel flavour vs the CPU
scripts/ci-gpu.sh             # the whole GPU CI pass: patch, build, all tests, validation
scripts/gpu-status.sh --pr N  # that pass on a pull request's commit, posted to it as a check
scripts/long-runs.sh          # ns-long NVE and NPT runs, GPU vs CPU (about 2 hours)
scripts/regressiontests.sh --download  # the GROMACS regression tests, five GPU passes (about 1 min)
```

To see where the GPU time goes, trace a run and summarize it, or compare two:

```bash
GMX_METAL_TRACE=run.tsv install-metal/bin/gmx mdrun -s topol.tpr -nb gpu -pme gpu
scripts/metal-trace.py summary run.tsv           # GPU time per kernel, idle time, host waits
scripts/metal-trace.py compare before.tsv run.tsv
```

Hosted CI has no usable GPU. To run the GPU checks on every pull request,
register a Mac as a self-hosted runner, or run them by hand with
`scripts/gpu-status.sh`, which posts the result to the pull request: see
[docs/ci-self-hosted.md](docs/ci-self-hosted.md).

The validation script compares each non-bonded flavour inside `mdrun`:
Ewald, RF, cut-off, twin cut-off, force switch, potential switch, LJ-PME,
and the LB combination rule. Energies agree with the CPU kernels to 1e-5
and pressure to 0.2 bar. It then runs PME on the GPU for each PME flavour
and compares the reciprocal-space energy, the pressure and every atom's
force (about 2e-6 RMS relative difference) with CPU PME. Last, it compares
bonded interactions on the GPU with the CPU (solvated lysozyme with
amber99sb-ildn, charmm27 and oplsaa: bonded energies to 1e-5, forces to 1e-6)
and 20-step trajectories with the update, SETTLE, LINCS and coupling on the
GPU against `-update cpu`.

The standalone kernel library and its tests:

```bash
cmake -S metal -B build/metal
cmake --build build/metal
ctest --test-dir build/metal -V
```

`test_nbnxm` runs the cluster-pair kernels on a water box with exclusions,
for every flavour, and compares forces, energies and the virial with a
double-precision reference. On an M4 Pro the relative RMS force error is
about 1e-6. `build/metal/bench_nbnxm 32000` times them: about 1 ms per force
evaluation for 96,000 atoms with Ewald real-space electrostatics.

The design, the validation results and the performance of each phase are in
[docs/metal-backend.md](docs/metal-backend.md).

## Working on the fork

Changes to GROMACS itself are kept as patches, not a full copy of its history:

```bash
scripts/apply-patches.sh      # apply patches/*.patch onto gromacs/
# commit inside gromacs/ as usual, then:
scripts/export-patches.sh     # write the series back to patches/
```

## License

LGPL-2.1-or-later, the same as GROMACS. GROMACS is © the GROMACS development
team; see `gromacs/COPYING` and `gromacs/AUTHORS`. This is an independent
project, not an official GROMACS release.
