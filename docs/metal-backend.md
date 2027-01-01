# Metal backend: design and roadmap

GROMACS offloads work to GPUs through CUDA, HIP, SYCL and OpenCL. None of
these is a good fit for Apple GPUs: Apple has deprecated OpenCL, and there is
no CUDA, HIP or mainstream SYCL implementation for Metal. This project adds
a **Metal** backend so `mdrun` can use the GPU in Apple Silicon Macs.

## Facts that shape the design

- **Unified memory.** CPU and GPU share physical memory. `MTLStorageModeShared`
  buffers could make host↔device copies unnecessary, with the CPU writing
  coordinates and reading forces in place. Phase 2 still performs real
  copies, keeping GROMACS' stream-ordered semantics, each through a staging
  buffer. Phase 17 drops the staging buffers and CPU copies for pinned host
  memory; the GPU-side blit between host memory and the device buffer
  remains.
- **FP32 only.** Apple GPUs have no FP64. GROMACS GPU kernels are already
  mixed precision (FP32), so this matches. Double-precision builds stay CPU-only.
- **SIMD-group width of 32**, like a CUDA warp. The NBNXM GPU cluster layout
  (8×8 clusters split over a warp) maps onto it with `simd_shuffle` and
  `simd_sum`.
- **Runtime kernel compilation** (`newLibraryWithSource`) works like the
  OpenCL JIT path GROMACS already has, so kernel flavours (Coulomb type,
  LJ combination rule, energy on or off) can be picked with function
  constants instead of a combinatorial set of precompiled kernels.

## Phases

| Phase | Scope | Where | Status |
|---|---|---|---|
| 0 | Standalone LJ + reaction-field kernel, CPU reference, tests | `metal/` | **done** |
| 1 | Port the NBNXM cluster-pair kernel (from `src/gromacs/nbnxm/opencl/nbnxm_ocl_kernel.clh`) to MSL, Ewald and LJ-PME variants, exclusion masks, pruning kernel | `metal/` | **done** (standalone; list built on the CPU by `metal/`) |
| 2 | `GMX_GPU=Metal` in CMake; `DeviceContext`, `DeviceStream`, `DeviceBuffer`, `GpuEventSynchronizer` implementations in `src/gromacs/gpu_utils/`; hook the kernels into `nbnxm/metal/` | `patches/` | **done**: `mdrun -nb gpu` runs short-range non-bonded on the GPU |
| 3 | PME on the GPU: spline/spread, solve and gather kernels, and a 3D FFT | `patches/` | **done**: `mdrun -pme gpu` runs all of PME on the GPU, with a built-in Metal FFT instead of VkFFT |
| 4 | GPU update and constraints (LINCS/SETTLE), bonded interactions, GPU-resident steps | `patches/` | **done**: `mdrun -update gpu` keeps the state on the GPU between search steps; `-bonded gpu` runs every bonded type the GPU path supports |
| 5 | GPU performance: profile the step, remove scheduling bubbles, faster FFT | `patches/` | **done**: one command queue for all streams and a paired real-to-complex FFT; 16% faster at 97k atoms, 42% at 12k |
| 6 | Test coverage: the full GROMACS test suite on the Metal build, tests in CI | `.github/`, `scripts/` | **done**: all 104 test binaries pass on the GPU; CI builds and runs them |
| 7 | Free-energy non-bonded kernels on the GPU (`-nbfe gpu`) | `patches/` | **done**: perturbed pairs, their energies, dV/dλ and foreign-λ energies on the GPU; the kernel is 7.5× faster than the CPU one on 6 threads |
| 8 | Large-grid FFT speed: grid sizes with odd prime factors | `patches/` | **done**: symmetric radix-11 and radix-13 butterflies; the 3D FFT is 3.1× faster at 104³ and 2.1× at 88³, and the 104³ FEP run 23% faster |
| 9 | Non-bonded kernel speed | `docs/` | **done, no code change**: profiled the cluster-pair kernel and tried eight changes; none was faster, so the kernel is unchanged (findings below) |
| 10 | Reproducible non-bonded kernels | `nbnxm/`, `mdrun/`, `taskassignment/`, `scripts/` | **done**: `mdrun -reprod -nb gpu` gives bitwise-identical runs, 1.8–2.6× faster than `-reprod` with non-bonded on the CPU (patch `0015`) |
| 11 | Reproducible PME | `ewald/`, `mdrun/`, `scripts/` | **done**: `-reprod` can run PME on the GPU too, 1.5–1.6× faster than phase 10's `-reprod` at 97k–102k atoms (patch `0016`) |
| 12 | Reproducible bonded interactions and update | `listed_forces/`, `mdlib/`, `gpu_utils/`, `scripts/` | **done**: `-reprod` can run everything but free-energy pairs on the GPU, at 0.82–0.87× the float speed (patch `0017`) |
| 13 | Reproducible free-energy kernels | `nbnxm/metal/`, `mdrun/`, `scripts/` | **done**: `-nbfe gpu -reprod` works, so every Metal GPU kernel has a reproducible mode (patch `0018`) |
| 14 | Several thread-MPI ranks | `gpu_utils/`, `scripts/` | **done**: domain decomposition and a separate PME rank validated, also under `-reprod`; one command queue per rank, up to 1.36× faster with a PME rank (patch `0019`) |
| 15 | Faster `-reprod` | `nbnxm/metal/`, `scripts/` | **done**: fixed-point atomics spread over lanes and one i-force addition per threadgroup; the `-reprod` non-bonded step takes 0.89–0.91× the time, up to 1.10× faster end to end (patch `0020`) |
| 16 | GPU CI on a self-hosted Mac | `.github/`, `scripts/`, `docs/` | **done**: `gpu` workflow and `scripts/ci-gpu.sh` build, test and validate on a real Apple GPU; incremental, 80 s for a one-file change; off until a runner is registered (no patch) |
| 17 | Zero-copy host transfers | `gpu_utils/` | **done**: pinned host memory is wrapped in no-copy Metal buffers, so copies to and from it need no staging buffer or CPU copy; 1.02–1.27× faster, most with update on the CPU (patch `0021`) |
| 18 | Fewer command buffers | `gpu_utils/` | **done**: clears and copies share a command buffer with the next kernel, and markers commit no empty command buffer; 10.7 command buffers per step instead of 18.8, 1.13–1.30× faster with update on the GPU (patch `0022`) |
| 19 | Trace tool | `scripts/`, `docs/` | **done**: `scripts/metal-trace.py` summarizes a `GMX_METAL_TRACE` trace (GPU time per kernel, idle time and its cause, command buffers and host waits per step) and compares two (no patch) |
| 20 | Faster host waits | `gpu_utils/` | **done**: host waits spin on per-command-buffer completion events instead of blocking, so the host resumes 33–41 µs after the GPU finishes instead of 57–74 µs; 1.23× faster at 12k atoms with update on the GPU, within noise elsewhere on a loaded CPU; fusing PME launches was measured first and would gain about 0.2% (patch `0023`) |
| 21 | Documented cross-queue waits | `gpu_utils/` | **done**: a stream on another queue waits for each earlier unfinished command buffer's own completion event, relying only on documented Metal ordering; markers commit no command buffer in multi-queue mode either (20.8 → 15.8 command buffers per step); no slower (patch `0024`) |
| 22 | Less host time per step | `gpu_utils/` | **done**: a profile showed the per-step GPU timing read blocking the main thread; GPU timings are now off by default, as with CUDA and SYCL (`GMX_ENABLE_GPU_TIMING=1` turns them on); 1.06–1.13× faster with update on the GPU (patch `0025`) |
| 23 | Failed command buffers and stuck waits | `gpu_utils/` | **done**: a failed command buffer counts as finished and is reported, even if it never signals; host waits stop mdrun with an error after `GMX_METAL_WAIT_TIMEOUT_S` (default 60 s), since a GPU fault on this Mac shows as a kernel that never ends; no slower (patch `0026`) |
| 24 | Overlap the half-step kinetic energy | `mdrun/` | **done**: the GPU idled before PME spread because mdrun waited for the velocities and ran compute_globals between steps, every 5 steps with `tau-t = 0.1`; the step before each communication step now defers its kinetic energy until the next step's GPU work is launched, with bitwise-identical results; 1.07–1.19× faster with update on the GPU (patch `0027`) |
| 25 | Long-run stability | `scripts/` | **done**: 1 ns of NVE and of NPT on the GPU and the CPU, and 10 ns of NPT on the GPU, for 12k waters and solvated lysozyme; the NPT averages agree within their errors, and the GPU's NVE drift is 0.4–0.7× the CPU's, set by the default pair-list buffer, not the GPU code (`scripts/long-runs.sh`, no patch) |
| 26 | Regression tests | `nbnxm/`, `mdlib/`, `taskassignment/` | **done**: the `regressiontests-2026.4` package passes in five passes (default, `-nb gpu -reprod`, 4 ranks with a PME rank, `-nbfe gpu`, `-nbfe gpu -reprod`); the free-energy kernels now get the current λ each step, so `-nbfe gpu` works with a changing λ (`scripts/regressiontests.sh`, patch `0028`) |
| 27 | Overlap the global communication step | `mdrun/` | **done**: a plain communication step with no signal raised now defers its `compute_globals` to just after the next step's `do_force()`, with bitwise-identical results; from 10,000 atoms up its velocity wait moves too; 1.085× for 12k waters, 1.047× for 34k, neutral (1.007×) for 4.7k-atom lysozyme (patch `0029`) |

Each phase is validated against the CPU SIMD path in the same build.
From phase 2 on, `scripts/validate-metal.sh` does this inside `mdrun`.
In phase 4, these GROMACS unit tests pass in a clean Metal build of the
patch series: `mdlib-test` (1042), `listed_forces-test` (132),
`ewald-test` (468), `fft-test` (17), `nbnxm-test` (189) and `gpu_utils-test`
(88). The leap-frog, LINCS, SETTLE, PME and FFT tests include runs on the
GPU. Phase 6 runs the whole unit and integration test suite on the Metal
build (see below). Phase 26 runs the regression tests (the separate
`regressiontests` package) against it.

## Phase 0 details

`metal/kernels/nonbonded.metal`: one thread per i-atom, j-atoms streamed
through 256-atom threadgroup tiles, minimum-image PBC, plain cutoff.
Conventions follow GROMACS:

- LJ: `V = C12/r^12 − C6/r^6`
- Reaction field: `V = f·qi·qj·(1/r + k_rf·r² − c_rf)`, with `k_rf` and
  `c_rf` as in `interaction_const_t` (ε_rf = 0 means ∞), and
  `f = 138.935458 / ε_r`.

The O(N²) all-pairs loop is a correctness baseline, not the final algorithm.
Phase 1 replaces it with the NBNXM pair list.

On an M4 Pro the test (`ctest --test-dir build/metal -V`) shows a relative
force error of about 1e-6 against the double-precision reference, and
about 10 ms per evaluation for 30,000 atoms.

## Phase 1 details

`metal/kernels/nbnxm.metal` is a port of GROMACS' OpenCL NBNXM kernels
(`nbnxm_ocl_kernel.clh`, `nbnxm_ocl_kernel_pruneonly.clh`) to the Metal
Shading Language.

**Data layout.** The structs in `metal/include/gmx_metal/nbnxm.h` have the
same fields, sizes and meaning as GROMACS' `nbnxn_sci_t`, `nbnxn_cj_packed_t`,
`nbnxn_im_ei_t` and `nbnxn_excl_t`: 8-atom clusters, 8-cluster
super-clusters, packed groups of 4 j-clusters, a cluster-pair split of 2,
32-word exclusion masks, and the 45 shift vectors with the central shift at
index 22. GROMACS' own pair search should be able to feed these kernels
without conversion. Until phase 2 hooks that up, `buildPairlist()` builds an
equivalent list on the CPU: xy columns sorted along z, 2×2×2 split of each
64-atom super-cluster, bounding-box search over the 27 nearest images, each
cluster pair stored exactly once.

**Execution.** One 64-thread threadgroup per i-entry is made of two 32-wide
SIMD-groups. Each SIMD-group handles half of every j-cluster, as each "warp"
does in CUDA and OpenCL. Apple GPUs have a SIMD width of 32, so the warp
code maps over directly:

| CUDA / OpenCL | Metal |
|---|---|
| warp vote `__any` | `simd_any` |
| shuffle reductions | `simd_shuffle_xor`, `simd_sum` |
| `atomicAdd` on forces | `atomic_fetch_add_explicit` on `atomic_float` (MSL 3.1) |
| preprocessor kernel flavours | function constants, one pipeline per flavour, cached |

**Flavours.** The kernel compiles into these variants:

- Coulomb: reaction-field, or Ewald with the analytical correction (`pmecorrF`).
- Van der Waals: plain cutoff with potential shift, or LJ-PME with the
  geometric combination rule for the grid part.
- Energies: on or off.

Exclusion forces, self-energy terms and shift forces (for the virial)
are computed as in GROMACS.

MSL has no `erf`, so the Ewald energy uses a Chebyshev `erfc` with a
fractional error under 1.2e-7.

**Rolling pruning.** `MetalNbnxm::prune()` follows GROMACS' prune-only kernel:

- The first call after a new list prunes it to `rlist`, keeping the mask
  in a separate buffer, and to `rlistInner` for the force kernel.
- Each later call re-prunes `1/numParts` of the list against the current
  coordinates.

**Validation.** `test_nbnxm` builds an SPC/E-like water box with
intramolecular exclusions. It compares every flavour, with and without
energies, against `computeNbnxmReference()`: a double-precision O(N²) loop
over minimum-image pairs that shares no code with the pair list. It also
moves atoms after the list is built and checks the result again after
rolling pruning. Errors on an M4 Pro, 4,500 and 15,000 atoms:

| Quantity | Error vs reference |
|---|---|
| Forces (relative RMS) | 0.7–1.5e-6 |
| LJ energy (relative) | ~2e-7 |
| Coulomb energy (relative) | 0.7–5.5e-6 |
| Virial (max element, relative) | ≤ 5e-7 |

**Performance** (`bench_nbnxm 32000`: 96,000 atoms, rc = 1.0 nm,
rlist = 1.1 nm, M4 Pro, median GPU time per force evaluation):

| Kernel | Time |
|---|---|
| RF, LJ cutoff, forces | 0.88 ms |
| Ewald, LJ cutoff, forces | 0.93–1.27 ms |
| Ewald, LJ cutoff, forces + energies | 1.23 ms |
| Ewald, LJ-PME, forces | 1.11 ms |
| Rolling prune, half the list | 0.13 ms |

These times cover the kernels only. Building the list on the CPU takes
about 300 ms at this size; in GROMACS that is done by its own pair search.

**Not covered in phase 1** (all but free energy were added in phase 2):

- Lorentz-Berthelot combination rule for LJ-PME
- Force-switch and potential-switch LJ modifiers
- Twin-range cutoffs (rvdw < rcoulomb)
- Free-energy perturbation (which GROMACS also runs on the CPU)
- Triclinic boxes (the CPU list builder assumes a rectangular box)

## Phase 2 details

`GMX_GPU=Metal` is a GROMACS GPU backend alongside CUDA, HIP, SYCL and
OpenCL. Build it with `scripts/build.sh --metal`, which installs to
`./install-metal`, and run `gmx mdrun -nb gpu`.

**Runtime layer** (`gpu_utils/metal_runtime.h`, `.mm`). This is a plain C++
interface. All Objective-C lives in one `.mm` file, because Apple's
`MacTypes.h` defines a global `Boolean` that clashes with GROMACS'
`enum class Boolean`. The pieces:

| GROMACS concept | Metal implementation |
|---|---|
| `DeviceStream` | an `MTLCommandQueue`; every operation is its own committed command buffer, executed in order |
| `DeviceBuffer<T>` | `TypedMetalBuffer<T>`, a handle to a shared-storage `MTLBuffer` |
| async H2D copy | host data snapshotted into a staging buffer at call time, then blitted in stream order |
| async D2H copy | blit into a staging buffer; the `memcpy` to host memory happens at the next host sync with that stream (`synchronize`, `GpuEventSynchronizer::waitForEvent`/`isReady`) |
| `GpuEventSynchronizer` | a value of a per-stream `MTLSharedEvent`; `enqueueWait` makes another queue wait for it on the GPU |
| GPU timers | command-buffer `GPUStartTime`/`GPUEndTime` |
| device detection | the system Metal device; GPU core count from the IORegistry; needs Apple7 or Metal 3 |

**Kernels** (`nbnxm/metal/nbnxm_metal_kernels.metal`). These extend the
phase 1 kernels and read GROMACS' own pair list and atom data directly. They
are embedded in `libgromacs` and compiled when `mdrun` starts. Function
constants select the flavour:

- Electrostatics: plain cut-off, reaction-field, or analytical Ewald.
  Tabulated Ewald requests map to analytical.
- Twin cut-off (rvdw < rcoulomb).
- LJ: cut-off with or without combination rules (geometric or LB),
  force switch, potential switch, or LJ-PME with a geometric or LB grid.
- Energies: on or off.
- Pruning: fused prune against `rlistOuter`, plus the prune-only kernel
  (first pass or rolling).

The host code (`nbnxm_metal.cpp`) follows `nbnxm_ocl.cpp` step for step.
The potential-switch force uses the derivative constants as CUDA and HIP do.

**Still on the CPU.** PME, bonded interactions, update and constraints,
GPU buffer operations, free energy and direct GPU communication. The
capability flags in `gpu_utils/capabilities.h` say so, and `mdrun` plans
around them, including PP–PME load balancing between the GPU non-bonded
work and CPU PME.

**Validation.** `scripts/validate-metal.sh` builds a 12,000-atom SPC/E
water box (OPLS-AA, plus AMBER for the LB rule). It reruns the frames of a
CPU trajectory with each flavour, using `-nb cpu` and `-nb gpu`, and also
compares the pressure of a step-0 run, which checks forces through the
virial. On an M4 Pro:

| Flavour | max rel. ΔE_LJ | max rel. ΔE_Coul | max ΔP (bar) |
|---|---|---|---|
| Ewald | 1.5e-6 | 6.0e-6 | 0.09 |
| Ewald, twin cut-off | 0.7e-6 | 4.6e-6 | 0.03 |
| Reaction-field | 1.1e-6 | 9.4e-6 | 0.03 |
| Plain cut-off | 0.9e-6 | 2.1e-6 | 0.07 |
| LJ force switch | 1.1e-6 | 3.9e-6 | 0.13 |
| LJ potential switch | 1.7e-6 | 3.6e-6 | 0.10 |
| LJ-PME | 1.3e-6 | 5.7e-6 | 0.08 |
| Ewald, LB rule | 0.9e-6 | 5.6e-6 | 0.03 |
| LJ-PME, LB grid | 4.8e-6 | 7.9e-6 | 0.10 |

A 4 ps NVT run of the same box (dynamic pruning, PME on the CPU) gives the
same averages as the CPU build: T = 299.95 K vs 300.09 K, and the conserved
energy agrees to 6e-5.

**Performance.** SPC/E water, PME with rc = 1.0 nm, 2 fs steps, h-bond
constraints, M4 Pro with 20 GPU cores, 14 OpenMP threads:

| System | CPU only | Metal non-bonded + CPU PME | Speed-up |
|---|---|---|---|
| 12,165 atoms | 103 ns/day | 170 ns/day | 1.65× |
| 97,320 atoms | 21.7 ns/day | 59.9 ns/day | 2.8× |

At 97k atoms the GPU's non-bonded kernel takes 2.0 ms per step and rolling
pruning 0.13 ms. PME, update and constraints now dominate CPU time, which is
what phases 3 and 4 move to the GPU.

**Known gaps:**

- The `X / q H2D` GPU timer reads zero. Upload timing is probably not
  attributed correctly yet.
- Only some of GROMACS' unit tests have been run against the Metal build
  (see phase 3), and none of the regression tests.
- Free-energy kernels are not implemented (`mdrun` keeps those on the CPU).

## Phase 3 details

`mdrun -pme gpu` (the default when the GPU does non-bonded work) runs all of
PME on the GPU: spline computation and charge spreading, the forward 3D FFT,
the reciprocal-space solve with energy and virial, the inverse FFT and
force gathering. `-pmefft cpu` runs only spread and gather on the GPU.

**Kernels** (`ewald/pme_metal_kernels.metal`). These port the OpenCL PME
kernels to MSL and are driven by the PME GPU host code shared with
OpenCL, CUDA and SYCL (`pme_gpu_internal.cpp`):

| Kernel | Notes |
|---|---|
| spline and spread | 16 threads per atom, threadgroups of 256; charges added to the grid with `atomic_float` |
| solve | one pipeline per grid ordering, with and without energy and virial; reduction with `simd_sum`, then threadgroup memory, then one atomic add per threadgroup |
| gather | 16 threads per atom; force sums with `simd_shuffle_xor` |

Function constants pick the variant (spline computation, spreading, one or
two grids, grid ordering, energy and virial). The kernel parameters
(`PmeGpuKernelParams`) are passed as inline bytes. Their layout comes from
`pme_gpu_types.h`, compiled into the kernel source, and `static_assert`s
check its size and field offsets against the host values. `metalutils.h`
provides `prepareGpuKernelArguments()` and `launchGpuKernel()` with the
OpenCL signatures, so the shared host code needs no Metal-specific paths.

As with OpenCL, the unsupported options are:

- the ThreadsPerAtom::Order layout;
- PME decomposition over several GPUs;
- GPU-direct PME–PP communication;
- PME pipelining.

**FFT** (`fft/gpu_3dfft_metal.cpp`, `fft/gpu_3dfft_metal_kernels.metal`).
The roadmap planned to use VkFFT's Metal backend. That needs Apple's
`metal-cpp` headers as an extra dependency. Instead, a built-in FFT
(`FftBackend::Metal`, reported as "GPU FFT library: Metal (built-in)")
does the out-of-place real-to-complex and complex-to-real transforms PME
needs. How it works:

- Each 3D transform is three batched 1D passes (z, then y, then x, reversed
  for the inverse) encoded in one command buffer.
- Each line is transformed in threadgroup memory by a mixed-radix Stockham
  FFT. Each radix (2, 3, 4, 5, 7, 11, 13) is its own unrolled stage.
- Any other prime factor falls back to a direct DFT.
- Twiddle factors are computed in double precision on the host.
- Grid dimensions up to 1024 are supported, far beyond normal PME grids.

GROMACS' `fft-test` passes with it.

**Validation.** Compared with CPU PME, using the CPU build as the reference:

- `scripts/validate-metal.sh` now also runs PME on the GPU for every PME
  electrostatics flavour. It compares the reciprocal-space energy over the
  rerun frames, and the step-0 pressure and every atom's force. On an M4 Pro:

  | Flavour | max rel. ΔE_recip | RMS rel. ΔF | max ΔP (bar) |
  |---|---|---|---|
  | Ewald | 4.2e-6 | 2.1e-6 | 0.04 |
  | Ewald, twin cut-off | 4.2e-6 | 2.0e-6 | 0.09 |
  | LJ force switch | 5.7e-6 | 2.1e-6 | 0.06 |
  | LJ potential switch | 5.4e-6 | 2.0e-6 | 0.05 |
  | Ewald, LB rule | 4.1e-6 | 2.1e-6 | 0.06 |

- Grids that use every radix and odd sizes give the same agreement (about
  2.1e-6 RMS relative force difference, E_recip to 1e-5): 37×44×45,
  64×63×50, 17×128×96, 120×98×81, 84³ and 26×33×39.
- GROMACS' `ewald-test` passes on the GPU: 96 spline/spread, gather and
  solve tests run there. The other 96 GPU cases are skipped, as on other
  GPUs, because they use interpolation orders other than 4.
- A 4 ps NVT run of the 12k water box gives T = 300.46 K (CPU 300.09 K), and
  the conserved energy agrees with the CPU run to 5e-5.

**Performance.** Same systems and settings as phase 2:

| System | CPU only | Metal non-bonded + CPU PME | Metal non-bonded + GPU PME |
|---|---|---|---|
| 12,165 atoms | 103 ns/day | 170 ns/day | 196 ns/day (1.9×) |
| 97,320 atoms | 21.7 ns/day | 57–60 ns/day | 73.7 ns/day (3.4×) |

At 97k atoms with an 84³ grid, the GPU timings per step are:

| Kernel | Time per step |
|---|---|
| non-bonded | 0.90 ms |
| spread | 0.14 ms |
| forward FFT | 1.0 ms |
| solve | 0.02 ms |
| inverse FFT | 0.16 ms |
| gather | 0.09 ms |

The forward FFT time includes waiting behind the non-bonded kernel on the
other queue, so its real cost is lower. It also transforms the real z lines
as complex ones, so a real-input FFT would roughly halve that pass. PME
tuning works and settles on a finer grid than the CPU-PME run would.

**Known gaps:**

- No PME decomposition or GPU-direct PME–PP communication (as with OpenCL).
- PME GPU timings are off by default in upstream GROMACS, so the log's GPU
  timing table does not list PME kernels.

Fixed along the way, in GROMACS itself (patch 0006): when an error was
thrown after the GPU streams existed, such as a kernel compile failure,
`mdrun` crashed while unwinding instead of printing the error. The stream
manager is now destroyed after the tasks that use it, as on the normal exit
path.

## Phase 4 details

**GPU update and constraints.** `mdrun -update gpu` (chosen by default when
non-bonded and PME run on the GPU and the input allows it) does the leap-frog
integration, LINCS, SETTLE and the coordinate scaling of pressure coupling on
the GPU. With it the coordinates, velocities and forces stay on the GPU between
search steps, as on CUDA, HIP and SYCL. The Metal parts are the backend launch
functions in `mdlib/update_gpu_internal_metal.cpp` and their kernels in
`mdlib/update_metal_kernels.metal`. The host code is the shared GROMACS GPU code,
used as is: `leapfrog_gpu.cpp`, `lincs_gpu.cpp`, `settle_gpu.cpp`,
`update_constrain_gpu_impl.cpp` and `gpuforcereduction_impl.cpp`.

- The leap-frog kernel uses function constants for the number of T-coupling
  groups and for Parrinello-Rahman velocity scaling. Only the diagonal case
  exists, because the shared code never asks for the anisotropic one.
- LINCS is a port of the CUDA kernel: coupled constraints are solved inside
  one threadgroup of 256 threads, with the virial reduced in threadgroup
  memory.
- SETTLE does one water per thread and also computes the virial.
- GPU buffer ops: a new `nbnxm_x_to_xq` kernel converts coordinates to the
  non-bonded layout on the GPU. The force reduction kernel sums the
  non-bonded, PME and CPU forces on the GPU. The `BufferOps` and `Update`
  capabilities are now on for Metal.
- `gmx::metal::KernelLibrary` (in `gpu_utils/metalutils.cpp`) compiles an
  embedded kernel source once, on first use. It caches a pipeline for each
  kernel name, set of function constants and threadgroup size.

**Bonded interactions on the GPU.** `mdrun -bonded gpu` runs bonds, angles,
Urey-Bradley, proper, periodic improper, improper and Ryckaert-Bellemans
dihedrals, and the LJ-14 and Coulomb-14 pairs on the GPU. This is the same set
of types as the other GPU backends. Other types, such as CMAP, stay on the CPU.

- `listed_forces/listed_forces_metal_kernels.metal` ports `bonded_kernel_gpu`
  and its device functions. The virial and the energies are function
  constants.
- The host code is `listed_forces_gpu_impl_gpu.cpp`, shared with CUDA, HIP
  and SYCL. `listed_forces_gpu_internal_metal.cpp` only launches the kernel.
- Shift forces for the virial are summed in threadgroup memory. Metal has no
  float atomics there, so the sums use compare-and-swap on 32-bit words.
- Energies are summed per SIMD-group, then added atomically.
- The kernel reads `t_iparams` as words. `static_assert`s on the host check
  its offsets, the order of the interaction types and the number of shift
  vectors.

**Validation** (part of `scripts/validate-metal.sh`):

- **Bonded.** Solvated lysozyme (the first 10 residues of 1AKI from the
  GROMACS test data, 3,775 atoms) is set up with amber99sb-ildn, charmm27 and
  oplsaa, which between them use every bonded type above. Step 0 is run with
  `-bonded gpu` and with `-bonded cpu`.
  - Every bonded energy term agrees to 8e-6 relative difference. The log
    prints 6 digits, so that is its rounding.
  - The total force agrees to 8e-7 RMS relative difference.
  - The pressure agrees to 0.01 bar.
- **Update.** 20-step runs with `-update gpu` and with `-update cpu` are
  compared atom by atom:
  - SPC/E water with SETTLE, v-rescale and C-rescale;
  - the same water with Berendsen and Parrinello-Rahman;
  - lysozyme with LINCS on its h-bonds, SETTLE on the water and two
    T-coupling groups.

  After 20 steps the coordinates differ by at most 1.4e-5 nm, which is the
  precision `gmx dump` prints. The RMS velocity difference is 5e-5 to 7e-5 of
  the RMS velocity.
- **Longer runs.** A 4 ps NVT run of the 12k water box with everything on the
  GPU gives T = 299.6 K (CPU 300.1 K) and a conserved energy within 5 kJ/mol
  of the CPU run. On flexible water with LINCS (h-bonds, order 4, one
  iteration) the constraint RMSD is 1.34e-6, against 1.33e-6 on the CPU.

**Performance.** Same water systems and settings as phases 2 and 3, all on
the GPU (`-nb gpu -pme gpu -update gpu`):

| System | CPU only | Phase 3 (CPU update) | Phase 4 (GPU update) |
|---|---|---|---|
| 12,165 atoms | 103 ns/day | 196 ns/day | 279 ns/day (2.7×) |
| 97,320 atoms | 21.7 ns/day | 73.7 ns/day | 90.0 ns/day (4.1×) |

Lysozyme in water, 27 copies (101,925 atoms), h-bond constraints, v-rescale
and C-rescale, 14 CPU threads:

| Bonded | Update | ns/day |
|---|---|---|
| CPU only (no GPU) | CPU | 16.2 |
| CPU | CPU | 63.9 |
| CPU | GPU | 75.8 |
| GPU | GPU | 73.6 |

Both systems are GPU-bound with the update on the GPU. At 97k atoms the CPU
spends 83% of the step waiting for the non-bonded kernel, and the speed is
the same with 4 CPU threads as with 14. So `-bonded gpu` adds GPU work that
the idle CPU cores would do for free: it is 2–3% slower here, even with 2
threads. By upstream's default rule, `mdrun` moves bonded interactions to the
GPU only when the CPU also does PME (or LJ-PME). With PME on the GPU they stay
on the CPU unless `-bonded gpu` is given. That flag is worth trying with few
CPU cores or with many bonded interactions per atom.

**Known gaps:**

- No CUDA-graph-style step scheduling and no GPU-direct halo exchange or
  PME–PP communication. Like OpenCL, the Metal backend runs one rank per GPU.
- Free-energy perturbation of bonded interactions stays on the CPU, as on
  other GPUs.

## Phase 5 details

Phase 5 is about speed: no new features. Patches `0010` and `0011`.

**Profiling.** `GMX_METAL_TRACE=<file>` writes a trace at exit. It has one line per
command buffer: the queue, the kernel names (or copy, clear, marker,
wait), when the CPU committed it, and when the GPU started and finished
it. It also records host waits. With everything on the GPU at 97k atoms
(`-nb gpu -pme gpu -update gpu`), a phase-4 step took 1.92 ms. Of that,
about 400 µs (21%) the GPU did nothing. Each cross-stream wait between
the local non-bonded, PME and update queues is a shared-event signal and
wait. On the M4 Pro each pair left a 30–60 µs gap.

**One command queue.** All GROMACS device streams now share one
`MTLCommandQueue` (set `GMX_METAL_MULTI_QUEUE` to get one per stream back).
On one queue, Metal's hazard tracking orders command buffers that use the
same buffers and still runs independent ones at the same time: the
non-bonded kernel and the PME FFTs overlap in the trace. The markers and
waits GROMACS records are then already satisfied. GPU idle time per step
fell from about 400 µs to about 130 µs.

**FFT.** The z pass of the real-to-complex FFT now transforms two real
lines as one complex line, and separates the two spectra with the
conjugate-symmetry identities. The complex-to-real pass does the same in
reverse. Each pass has its own pipeline, with the line length, radices,
mode, direction and strides as function constants, so the Stockham stages
unroll. A threadgroup transforms 1024 complex elements: 16 KiB of
threadgroup memory, sized at dispatch. The passes are limited by memory
bandwidth (about 120 GB/s each). At 84³:

| Pass | Phase 4 | Phase 5 |
|---|---|---|
| z (real ↔ complex) | 72 µs | 40 µs |
| y | 47 µs | 44 µs |
| x | 46 µs | 43 µs |

PME runs alongside the non-bonded kernel, so the faster FFT shows little
in ns/day at this size. It helps more when PME is the longer of the two.

**Where a 97k-atom step goes now** (about 1.44 ms on the GPU, median step):

- The non-bonded kernel: about 850–990 µs, overlapping spread, FFT and solve (about 510 µs).
- Then gather (80 µs).
- Then a serial tail: force reduction, leap-frog, SETTLE and x-to-xq (about 90 µs).

Every tenth step and the step before it (T-coupling, and the leap-frog
half-step kinetic energy) copies the velocities to the host. The CPU
then computes the kinetic energy before it launches the next step. Those
steps take about 1.85 ms, and they raise the mean step to about 1.6 ms.
`KMP_BLOCKTIME=infinite` keeps the OpenMP threads spinning between steps.
This halves the kinetic-energy time (140 → 65 µs) and gains about 1%,
but it keeps every OpenMP thread busy, so it is not the default.

**Non-bonded kernel.** The kernel is unchanged. To see where its 860 µs go,
variants with parts switched off were timed back to back. They were run
only as repeats into a scratch force buffer, so the simulation itself
stayed correct:

| Variant | Time |
|---|---|
| Full kernel | 857 µs |
| No j-force reduction and atomics | 754 µs |
| No i-force atomics | 847 µs |
| No Ewald correction | 766 µs |
| No pair math (loads, masks, distance test only) | 537 µs |
| Loop skeleton only | 213 µs |

The pair math is the largest part, then the j-force reduction and the
Ewald correction. None of these attempts helped, so the kernel stays as
it was:

- a CUDA-style transposing j-force reduction (same speed);
- unrolling the i-cluster loop (same speed);
- tabulated Ewald instead of analytical (3% slower);
- launching PME before the non-bonded kernel (10% slower per step).

**Validation.** `scripts/validate-metal.sh` passes. Its step-0 pressure
checks for non-bonded and PME now use `-update cpu`. Since phase 4 the
update runs on the GPU by default, and with it the step-0 pressure of the
12k water box differs from the CPU by 0.2–0.5 bar, against 0.03–0.08 bar
with the CPU update. That difference comes from the GPU constraint
virial, which the update section checks on its own (0.11–0.15 bar over
20 steps). PME on the GPU with the new FFT: max relative ΔE_recip
3.7e-6 to 5.6e-6, RMS relative ΔF 2.0e-6 to 2.2e-6, ΔP 0.04–0.08 bar.
`fft-test` (17 tests, including odd grid sizes and odd line counts on
the GPU) and the other unit tests listed above pass in a clean build of
the series.

**Performance.** All on the GPU (`-nb gpu -pme gpu -update gpu
-notunepme`), 6 OpenMP threads. Phase 4 and phase 5 runs alternated in
the same session (phase 4 = `GMX_METAL_MULTI_QUEUE=1`, which restores its
queue layout), median of three:

| System | Phase 4 | Phase 5 | Gain |
|---|---|---|---|
| SPC/E water, 12,165 atoms | 333 ns/day | 475 ns/day | 1.42× |
| SPC/E water, 97,320 atoms | 92.3 ns/day | 106.7 ns/day | 1.16× |
| Lysozyme in water, 101,925 atoms | 80.8 ns/day | 82.2 ns/day | 1.02× |

The lysozyme system (bonded interactions on the CPU, LINCS, two
T-coupling groups) gains little. It has not been profiled yet.

These are 6-thread numbers on a busy machine, so they are not comparable
with the 14-thread tables of earlier phases. Compare the columns within
this table.

## Phase 6 details

Phase 6 runs the whole GROMACS test suite against the Metal build and
puts it in CI. It changes no GROMACS code, so the patch series is still
`0001`–`0011`.

**The full suite on an M4 Pro.** `ctest` in a Metal build with
`GMX_BUILD_UNITTESTS=ON` registers 104 test binaries: unit tests, the mdrun
integration tests and the thread-MPI tests. All 104 pass, in about 50
seconds. Across them 6,326 test cases run and 833 are skipped. The mdrun
integration tests use the GPU: their runs report "1 GPU selected for this
run", with the PP and PME tasks on GPU 0.

Every skip is an upstream limit of the build or the feature, the same on
other GPUs or in the same CPU build. None is specific to Metal. (A
skipped case can give more than one reason, so the rows add up to more
than 833.)

| Skip reason | Cases |
|---|---|
| PME on the GPU: only interpolation order 4, no LJ-PME | 216 |
| No 2xNN SIMD kernels on ARM NEON | 127 |
| CPU PME solve does not do XYZ grid ordering | 96 |
| Invalid domain-decomposition test configurations | 76 |
| Plain-C reference kernel: no analytical Ewald, no combination rules | 132 |
| FMM not configured | 84 |
| GPU-aware MPI or separate PME ranks not available in a thread-MPI build | 92 |
| Listed-forces types that grompp does not convert | 40 |

Not run yet: the tests of an MPI build. (Phase 26 runs the regression
tests, the separate `regressiontests-2026.4` package.)

**CI.** (Later, the three CI jobs became steps of one job, "macOS (Apple
Silicon)": with three jobs, GitHub's short supply of macOS arm64 runners
left most jobs cancelled without a runner.) The "GROMACS (Metal GPU backend)" job now builds with
`scripts/build.sh --metal --tests`, which also runs the quick unit tests,
and then runs the mdrun integration tests. GitHub's macOS runners expose
only an "Apple Paravirtual device", and the backend reports it as
incompatible. So in CI the GPU cases skip, as `validate-metal.sh` does
there. The job still checks that the Metal build compiles its tests, that
its CPU paths are correct, and that mdrun falls back cleanly when no usable
GPU is present. Locally, with `GMX_DISABLE_GPU_DETECTION=1` to get the same
situation, the 53 quick unit tests and the 30 integration tests pass.
Testing on the GPU itself still needs an Apple Silicon machine with a real
GPU, such as a self-hosted runner (phase 16 adds that job).

## Phase 7 details

Phase 7 ports upstream's GPU free-energy kernels, so far CUDA-only, to
Metal (patches `0012` and `0013`). With `mdrun -nbfe gpu`, the perturbed
atom pairs of an alchemical run stay on the GPU with the rest of the
non-bonded work. As upstream, the GPU free-energy path is opt-in: the
default `-nbfe auto` keeps it on the CPU.

**What runs on the GPU.** Two MSL kernels, ports of
`nbfe_cuda_kernel.cuh` and `nbfe_foreign_cuda_kernel.cuh`:

- `nbnxm_fep_kernel`: forces and shift forces of the perturbed pairs, and
  on energy steps their Coulomb and LJ energies and dV/dλ.
- `nbnxm_fep_foreign_kernel`: on dH/dλ output steps, the energies and dV/dλ
  at every foreign λ, which `dhdl.xvg` needs. It runs when soft-core is on
  and the run has foreign λ values.

Both use the Beutler soft-core with sc-power 1 or 2, A and B states, and
the atom-pair free-energy list that the search builds. One 32-wide
SIMD-group takes one perturbed i-atom, one j-atom per lane. The flavours
are function constants: plain cut-off, reaction field or Ewald
electrostatics; plain, geometric or Lorentz–Berthelot LJ; force or
potential switch; twin cut-off. MSL has no `erf`, so the Ewald exclusion
correction uses a Taylor series below 0.5 and 1 − erfc above. The self
pair has β·r ≈ 2·10⁻³, where 1 − erfc would lose most of its digits. The
kernels live in their own library, which is compiled at the first
free-energy launch.

The host side was already backend-neutral, apart from the upload of the
per-atom A/B charges and LJ parameters, which was CUDA-only. `0012`
enables it for Metal. `0013` sets the `NonbondedFE` capability and adds two
Metal-only refusals to the `-nbfe gpu` check:
- **LJ-PME**: the kernels have no LJ-Ewald flavours.
- **A non-zero `delta-lambda`**: λ goes to the device once at setup, so a
  changing λ would otherwise be ignored without warning. (Phase 26 passes
  the current λ at each step and drops this refusal.)

Upstream's other limits stay: Beutler soft-core only, no expanded
ensemble.

**Validation.** Three checks, on an M4 Pro:

- **`MdrunFEPTests`**: all 12 FreeEnergyReferenceTest systems run with
  `-nbfe gpu` (the log says "Non-bonded free-energy calculations on the
  GPU") and pass. The tests check energies, dV/dλ and every `dhdl.xvg`
  column against reference data from the CPU.
- **CPU vs GPU, step by step**: the test systems are small and use PME with
  force switch, and in single precision the tests compare no forces. So a
  separate script compared step-0 forces, energies, dV/dλ, the virial and
  the `dhdl.xvg` columns between `-nbfe cpu` and `-nbfe gpu`. It covered
  26 configurations built from the test systems:
  - analytical Ewald with force switch, potential switch and potential
    shift; twin cut-off; reaction field; plain cut-off;
  - soft-core off; sc-power 2; λ states 0, 4, 12 and 19;
  - decoupling with and without intramolecular coupling; a net-charge
    system;
  - LJ parameters: the switched-LJ variants use the type table and the
    others the geometric combination rule; eight were repeated with
    Lorentz–Berthelot rules.

  Forces agree to the precision `gmx dump` prints: the RMS difference is at
  most 1·10⁻³ kJ mol⁻¹ nm⁻¹, against force RMS values of 830–1,100.
  Energies and dV/dλ agree to the printed six digits. Foreign-λ energies
  agree to 2·10⁻³ kJ/mol.
- **Full suite**: the whole test suite still passes, 104 of 104 binaries.

**A virial difference, traced to upstream's CPU path.** With reaction
field or plain cut-off, and only there, one virial component differed
between the CPU and GPU free-energy runs: Vir-YY, by up to 20 kJ/mol, in
these triclinic test boxes. Forces and energies were identical. To find the
correct value, a copy of the system with flexible water (no constraints)
was run with all coordinates and the box scaled along y by 1 ± ε. The
finite difference gives Ξ_yy = ½ dE/dε, stable at −881.8 to −882.0 for ε
from 0.001 to 0.004. The three runs gave:

| Run | Vir-YY (kJ/mol) |
|---|---|
| `-nbfe gpu` (this phase) | −881.9 |
| `-nb gpu -nbfe cpu` | −860.3 |
| `-nb cpu` | −875.9 |

So the GPU kernel is right, and upstream's CPU free-energy path is off for
this case. Plain cut-off shows the same pattern, but there the force jumps
at the cut-off and the finite difference is not a usable reference.
Non-perturbed runs, and all PME runs, agree to six digits. The CPU-side
cause was not investigated here.

**Performance.** The test was 64 copies of the "relative" system (an
asparagine with perturbed charges and types, in water): 11,328 atoms with
64 perturbed molecules, in a triclinic box. Runs used 6 OpenMP threads and
`-notunepme`; figures are the median of 3 runs. Upstream refuses GPU
update for this system because it perturbs masses and constraints, so
update ran on the CPU in all cases.

| Setup | `-nbfe cpu` | `-nbfe gpu` |
|---|---|---|
| Free-energy kernel alone, per step | 1.27 ms (CPU, 6 threads) | 0.17 ms (GPU) |
| Reaction field, SD, 2 fs | 69.3 ns/day | 87.5 ns/day (1.26×) |
| PME on the GPU, md-vv, 1 fs | 22.7 ns/day | 24.4 ns/day (1.07×) |
| PME on the GPU, SD, 2 fs | 33.5 ns/day | 33.0 ns/day |

The end-to-end gain is only as large as the CPU time the move frees. In
the PME runs the GPU is the critical path. The PME grid is 104³ (the box
is 12 nm), and its two FFTs take 1.7 ms per step, ten times the
free-energy kernel. Moving the free-energy work onto the GPU then adds GPU
time without shortening the step. The FFT at this size is the obvious next
target for performance.

## Phase 8 details

Phase 8 speeds up the built-in Metal FFT for PME grids whose sizes have
large odd prime factors. Those grids were the slow case left by phase 7:
the 104³ grid of the free-energy test took 1.7 ms per step in its two
FFTs.

**Profiling.** A standalone benchmark timed the 3D FFT from the
`GMX_METAL_TRACE` command-buffer trace. Launch overhead is not the issue:
the GPU is idle for 0.5 µs between transforms. Sizes made of factors 2
and 4 ran at 170–195 GB/s, close to the memory bandwidth of the M4 Pro
(about 273 GB/s peak). Sizes with a factor 11 or 13 did not:

| Grid | Factors | GPU time per 3D FFT | Effective bandwidth |
|---|---|---|---|
| 96³ | 4·4·2·3 | 124 µs | 168 GB/s |
| 128³ | 4·4·4·2 | 256 µs | 196 GB/s |
| 88³ | 4·2·11 | 198 µs | 84 GB/s |
| 104³ | 4·2·13 | 421 µs | 65 GB/s |

Timing each pass on its own showed the cause. At 104³ all three passes took
about 140 µs, including the contiguous z pass, so the time went into
computation, not memory access. The odd-prime Stockham stages were a direct
R-point DFT: (R−1)² complex multiplies per butterfly, with the twiddle
factors loaded from device memory.

**The change.** Radix 11 and 13 now use a symmetric butterfly. Inputs r
and R−r are paired, a_r = v_r + v_{R−r} and b_r = v_r − v_{R−r}. Outputs
X_k and X_{R−k} then share Σ a_r cos(2πrk/R) and differ only in the sign of
i Σ b_r sin(2πrk/R). That takes a quarter of the real multiplies. The
coefficients are written as literals: R and m are compile-time constants
in the kernel, so the `switch` in `rootOfUnity()` folds away. A
program-scope `constant` table of the same values did not fold. It slowed
every size, even the radix-2 and radix-4 ones, and was dropped.

The same butterfly also made the radix-3, 5 and 7 stages faster: the 84³
FFT ran 1.5× faster. But in `mdrun` with 12k waters (a 42³ grid, 2·3·7),
the run was 10% slower. The FFT itself was faster there too. The
non-bonded kernel, which runs on the GPU at the same time, took 30% longer.
This was repeated with the run order varied, and with an unchanged kernel
as a control. The cause was not tracked further, so radix 3, 5 and 7 keep
the direct DFT.

**Accuracy.** The benchmark compares the forward transform of random data
with a double-precision DFT at 17 wave vectors. On every grid tested
(9×10×13 up to 143×22×26 and 104³), the largest error is about 1.3×10⁻⁷ of
the largest coefficient, as before. The round trip still returns the input
to 6–7×10⁻⁷. The 42³ water run gives identical step-0 energies with the
old and new kernels. All 104 test binaries pass, `fft-test` included.

**Performance.** GPU time per 3D FFT (10th percentile of 300 transforms,
M4 Pro):

| Grid | Before | After | |
|---|---|---|---|
| 48³ | 24.3 µs | 24.3 µs | 1.00× |
| 64³ | 38.8 µs | 38.8 µs | 1.00× |
| 84³ | 120.0 µs | 119.1 µs | 1.01× |
| 88³ | 198.4 µs | 93.1 µs | 2.13× |
| 96³ | 123.5 µs | 123.6 µs | 1.00× |
| 100³ | 118.9 µs | 118.9 µs | 1.00× |
| 104³ | 421.1 µs | 134.5 µs | 3.13× |
| 108³ | 174.6 µs | 169.4 µs | 1.03× |
| 112³ | 236.1 µs | 233.8 µs | 1.01× |
| 120³ | 229.0 µs | 218.9 µs | 1.05× |
| 128³ | 256.2 µs | 237.4 µs | 1.08× |
| 144³ | 417.4 µs | 356.5 µs | 1.17× |

The gains at 120³ to 144³ were measured but not explained: those sizes have
no factor 11 or 13, and their kernel code did not change.

In `mdrun` (6 OpenMP threads, `-notunepme`, all of PME on the GPU), the
104³ free-energy system with SD (2 fs, `-nbfe gpu`) went from 33.9 to
41.6 ns/day (1.23×). The other benchmark grids, 84³ (97k waters), 42³
(12k waters) and 100³ (lysozyme), have no factor 11 or 13, so their FFT
code is unchanged. The two water systems ran within the noise of the old
kernel.

## Phase 9 details

Phase 9 profiled the non-bonded cluster-pair kernel. After phase 8 it is the
largest GPU cost per step: about 0.97 ms of the 2 ms step at 97k waters, and
0.93 ms for solvated lysozyme (102k atoms). The phase ends
without a code change, because no change that kept the forces right made the
kernel faster. This section records what was measured, so later work can
start from it.

**Method.** Kernel variants were loaded from a file through a temporary hook
and timed with the `GMX_METAL_TRACE` command-buffer trace. The time is the
median GPU time of the kernel in all-GPU runs (`-nb gpu -pme gpu -update
gpu`, `-notunepme`), taking the best of two interleaved rounds. Two
identical kernels timed this way agreed to 1% for 97k waters and lysozyme,
and to about 10% for 12k waters. With PME on the CPU instead, the GPU sat
idle between steps, clocked down, and two identical kernels differed by 16%.

**How busy the kernel is.** By GROMACS's own flop count, the 97k-water
kernel does 93 million pair interactions per step and runs at about
6 TFLOP/s. Work was added to the kernel, without changing the forces, to
see what each part costs:

| Added work | Kernel time |
|---|---|
| A second set of j-force atomic adds (add 2f, then −f) | +2.5% |
| A second evaluation of the Ewald correction polynomial | +13–15% |

The atomics are mostly hidden behind arithmetic; the Ewald correction is
about an eighth of the kernel.

**Variants tried** (kernel time relative to the unchanged kernel; above 1 is
faster):

| Change | 97k waters | Lysozyme |
|---|---|---|
| Tabulated Ewald correction (upstream's `coulomb_tab`, linear interpolation) | 0.95 | 0.99 |
| LJ parameter table instead of the Lorentz-Berthelot rule (`GMX_NO_LJ_COMB_RULE`) | 0.95 | 0.99 |
| i-cluster coordinates and LJ parameters in registers, not threadgroup memory | 0.90 | 0.92 |
| Fast reciprocal in the Ewald correction | 0.99 | 1.00 |
| x, y and z atomic adds spread over lanes (one instruction instead of three) | 0.99 | 1.00 |
| 2 super-clusters per threadgroup (128 threads) | 1.00 | 1.00 |
| 4 super-clusters per threadgroup (256 threads) | 0.94 | 0.98 |
| Fixed-point force sums with 32-bit integer atomics (two words per component)¹ | 0.88 | 0.87 |

¹ Timed against the previous build, since it changes the host code too.

The fixed-point version cost 9% and 15% in ns/day for the two systems, and
17% for 12k waters. It passed `scripts/validate-metal.sh`, and it had one
property the float kernel lacks. Three runs of the same step gave bitwise
identical forces (a reaction-field water box, no PME), while the float
atomics gave different forces on every run. A reproducible mode could be
built on it, at that cost. Upstream refuses `mdrun -reprod` with GPU
non-bonded interactions. Phase 10 builds that mode, as an option.

The pipeline of each flavour can run 1024 threads per threadgroup, and
Instruments recorded no register spills. So neither register pressure nor
threadgroups per core limit the kernel.

**A pitfall.** The first estimates came from variants that *removed* work:
no j-force atomics, no Ewald correction, or integer adds of garbage values.
These suggested 1.3–1.5× speedups. They were wrong. With wrong forces, the
system heats up within a few dozen steps, the rolling pruning drops most
pairs, and the kernel gets fast for that reason alone. A fixed-point kernel
built on that estimate turned out slower. Only variants that keep the forces
correct, as in the tables above, give usable numbers.

**Pruning interval.** Setting the dynamic-pruning interval
(`GMX_NSTLIST_DYNAMICPRUNING`) to 2, 4, 6 or 15 steps, against upstream's
choice of 10, changed ns/day by no more than the ±4% run-to-run noise of
this machine. 97k waters leaned towards less frequent pruning (93 against
86 ns/day at 15 steps), and lysozyme did not. Settling this would take
longer runs on an idle machine.

**What is left.** Finding where the time goes would need the GPU's
performance counters (ALU and memory-unit utilization). The default
Instruments counter set records only the ray-tracing unit; a custom counter
template would be the next step. The pair list itself (8×8 cluster pairs,
pruned per cluster pair) is upstream's design, so a gain beyond that would
need a different list layout.

## Phase 10 details

Phase 10 makes `mdrun -reprod` work with non-bonded interactions on the
GPU. Upstream refuses that combination, because GPU kernels add forces with
floating-point atomics. Floating-point addition is not associative, and the
order in which threadgroups run differs from run to run, so the sums
differ in the last bits. Over a few hundred steps those bits grow into
visibly different trajectories. With `-reprod -nb gpu`, two identical runs
on the same machine and build now give identical output, byte for byte.

**How the kernel sums.** A function constant, `kReproducible`, selects the
mode, so the default kernel is unchanged.

- *Forces* are summed in fixed point. Each force component is two 32-bit
  integers: a high word in kJ/mol/nm and a low word in units of
  2⁻¹⁶ kJ/mol/nm. A value is split as `hi = trunc(v)`,
  `lo = round((v − hi)·2¹⁶)`, which is exact in float up to the rounding of
  `lo`, and both words are added with integer atomics. Integer sums do not
  depend on the order of the additions. Each addition is rounded to
  2⁻¹⁷ kJ/mol/nm, far below the float error of the force itself. The low
  word cannot overflow unless one component gets more than 32,768 additions
  per step (it gets about a hundred), and the high word covers forces up to
  2³¹ kJ/mol/nm. The two words are kept apart rather than carried, so an
  addition is two independent atomics.
- *Energies and shift forces* (the virial) are not summed with atomics at
  all. Each SIMD-group writes its values to its own slot.
- *Three helper kernels* run after the non-bonded kernel, in the same command
  buffer. `nbnxm_fixed_to_f` adds the fixed-point forces to the float force
  buffer and zeroes them for the next step. `nbnxm_reduce_energies` sums the
  energy slots with a fixed tree in one threadgroup. `nbnxm_reduce_fshift`
  sums the shift-force slots per shift vector, in pair-list order. The last
  two run only on steps that need energies or the virial.

**What stays on the CPU.** (Phase 11 lets PME run on the GPU with `-reprod` too.) The other Metal GPU tasks (PME, bonded
interactions, the update and the free-energy kernels) still add with float
atomics. With `-reprod` they run on the CPU, where GROMACS's own `-reprod`
rules apply, and setting `-pme`, `-bonded`, `-update` or `-nbfe` to `gpu`
is an error that says why. Without `-nb gpu`, `-reprod` behaves as upstream
does and runs non-bonded interactions on the CPU too. PME tuning, which
depends on timings, is already off with `-reprod`.

**Reproducibility.** 500 steps of a 12k-atom water box, three runs each.
The table gives the first 8 hex digits of the MD5 of each run's energy file
and of its final coordinates:

| System | Kernel | Energy file | Final coordinates |
|---|---|---|---|
| Reaction-field | `-reprod` | `90fca84e` ×3 | `b701e0cf` ×3 |
| Reaction-field | float | 3 different | 3 different |
| PME | `-reprod` | `b1898e87` ×3 | `2694f16e` ×3 |
| PME | float | 3 different | 3 different |

**Validation.** `scripts/validate-metal.sh` has a new `-reprod` section.
For each of the nine non-bonded flavours, it compares the reproducible GPU
mode with the CPU: LJ and Coulomb energies over a trajectory, every atom's
force at step 0, and the step-0 pressure, which checks the shift-force
reduction through the virial. It then repeats the runs and requires
identical energy files and identical forces. All flavours pass. Relative
energy differences are at most 7×10⁻⁶ and RMS relative force differences
at most 1.9×10⁻⁶. Pressures are within 0.12 bar of the CPU, against a
tolerance of 0.5 bar. Step-0 energies printed in the log match the float
GPU kernel to all six printed digits. The 104 tests of the GROMACS suite
pass.

**Speed** (ns/day; median of 3 runs of 2000 steps, `-ntomp 6`; M4 Pro).
With `-reprod`, PME and the update run on the CPU, so the float column uses
the same layout (`-nb gpu -pme cpu -update cpu`):

| System | GPU float | GPU `-reprod` | CPU `-reprod` (upstream) |
|---|---|---|---|
| 12k waters | 105.1 | 98.7 (0.94×) | 55.5 |
| 97k waters | 27.8 | 27.5 (0.99×) | 10.6 |
| Lysozyme, 102k atoms | 24.0 | 22.3 (0.93×) | 9.2 |

The fixed-point sums make the kernel itself 13–17% slower (phase 9). With
PME on the CPU, the GPU waits for the CPU part of the step, which hides most
of that, so `-reprod -nb gpu` costs 1–7% here. It runs 1.8–2.6× faster than
`-reprod` without a GPU, the only choice upstream offers.

**Limits.** The output is reproducible on the same machine, binary and
thread count. Fixed point is not used to make results match other GPUs or
the CPU, which sum in other orders. A run with more than one rank
(`-ntmpi` > 1) also adds the non-local forces in fixed point, but that
case has not been tested for reproducibility. (Phase 14 tested it: such runs
repeat byte for byte.)

## Phase 11 details

Phase 11 extends phase 10's reproducible mode to PME. In phase 10, `-reprod`
kept PME on the CPU, and the CPU half of the step set the speed. Now
`-reprod -nb gpu` runs PME on the GPU too: with `-pme auto` (the default) for
Coulomb PME, and with `-pme gpu` or `-pmefft cpu` when asked. Bonded
interactions, the update and the free-energy non-bonded kernels still add
with float atomics, so they stay on the CPU, and asking for them on the GPU
is still an error. (Phase 12 moves bonded interactions and the update to the
GPU too.)

Of the PME kernels, two add with float atomics. Spreading adds each atom's
charge to 64 grid points, and the solve kernel adds each threadgroup's
energy and virial to 7 global values. Gather and the FFT have no atomics: each
atom's force is summed by fixed lanes, and each FFT output by a fixed
sequence of butterflies.

- *Spreading* adds to a fixed-point grid. Each grid point is two 32-bit
  integers, a high word in units of 2⁻¹⁶ and a low word in units of 2⁻³². A
  value is scaled by 2¹⁶, which is exact, then split as
  `hi = trunc(s)`, `lo = round((s − hi)·2¹⁶)`. Only the rounding of `lo` is
  inexact, by at most 2⁻³³, which is finer than float precision for grid
  values above about 10⁻³. The high word holds grid values up to 2¹⁵. The low word
  would overflow only after 32,768 additions to one grid point in a step, and
  a point gets one addition per atom whose 4×4×4 stencil covers it (about
  ten in water at the usual 0.12 nm spacing).
- *Conversion.* `pmeFixedGridToFloat` writes the fixed-point grid to the
  float grid and zeroes it for the next step. It runs after spreading and
  before anything reads the grid: the FFT, or the copy to the host when
  `-pmefft cpu` runs the FFT on the CPU.
- *Solve energy and virial.* With `-reprod`, each threadgroup of the solve
  kernel writes its 7 sums to its own slot. `pmeReduceSolveSlots` then adds
  the slots in a fixed order, in one threadgroup with a fixed tree.

As in phase 10, a function constant selects the mode. `mdrun` sets it before
the PME program is built, so the default kernels are unchanged.

**Reproducibility.** Three runs each, comparing MD5s of the energy file
(and of the final coordinates for the first):

| System | PME | Energy file |
|---|---|---|
| 12k waters, 500 steps | all on the GPU, `-reprod` | identical ×3 (coordinates identical too) |
| 12k waters, 500 steps | all on the GPU, float | 3 different |
| 12k waters, 300 steps | spread and gather on the GPU, FFT on the CPU, `-reprod` | identical ×3 |
| Perturbed charges (two grids), 300 steps | all on the GPU, `-reprod` | identical ×3 |

**Validation.** `scripts/validate-metal.sh` has a new section, "-reprod,
PME GPU". For the five flavours with Coulomb PME, it compares reciprocal
energies over the trajectory, every atom's force and the pressure at step 0
with the CPU. It then repeats the runs and requires identical bytes. All
pass, and the accuracy is that of the float PME kernels: reciprocal energy
within 5.8×10⁻⁶, RMS relative force within 2.2×10⁻⁶, and pressure within
0.12 bar. Phase 10's `-reprod` section now pins `-pme cpu`, so it still
checks the non-bonded kernels alone. Energies of the perturbed system match
the float kernels to all printed digits. The 104 tests pass.

**Speed** (ns/day; median of 3 runs of 2000 steps, `-ntomp 6`, `-notunepme`;
M4 Pro). "Float" runs the same tasks on the GPU as `-reprod` does
(`-nb gpu -pme gpu -bonded cpu -update cpu`):

| System | Float | `-reprod`, PME on GPU | `-reprod`, PME on CPU (phase 10) |
|---|---|---|---|
| 12k waters | 111.8 | 95.5 (0.85×) | 95.3 |
| 97k waters | 42.3 | 40.8 (0.96×) | 27.1 |
| Lysozyme, 102k atoms | 35.6 | 34.9 (0.98×) | 21.6 |

For the two large systems, `-reprod` is now 1.5× and 1.6× faster than in
phase 10, and 3.8× faster than `-reprod` without a GPU (10.6 and 9.2 ns/day,
from phase 10). For 12k waters, the CPU update limits the step, so moving
PME changes nothing. The float run there varied from 100 to 114 ns/day, so
its 0.85× is uncertain.

**What is left.** A float run with everything on the GPU reaches
66.7 ns/day for lysozyme, against 34.9 with `-reprod`. The gap is the
update and the bonded interactions, which `-reprod` keeps on the CPU. The
update kernels and the bonded kernel would need the same treatment:
fixed-point sums where they add forces or virial with atomics.

## Phase 12 details

Phase 12 finishes the reproducible mode of phases 10 and 11. The bonded
kernel and the update kernels (leap-frog, LINCS, SETTLE) get order-independent
sums, so `-reprod` can now run every Metal GPU task but one on the GPU. The
exception is the free-energy non-bonded kernels: `-nbfe gpu -reprod` is an
error, and perturbed pairs run on the CPU. (Phase 13 lifts this.) With `-nb gpu -reprod`, the other
tasks follow mdrun's usual defaults, so PME, bonded interactions and the
update go to the GPU when the system allows it.

**Bonded kernel.** Each thread computes one interaction and adds forces to
its atoms with float atomics. It also adds to shift forces, through a
compare-and-swap loop in threadgroup memory, and to the energy terms. With
`-reprod`, all three are summed in fixed point. Each value is two 32-bit
integers, a high word in units of 1 and a low word in units of 2⁻¹⁶ (kJ/mol/nm
or kJ/mol). Shift forces and energies are summed per threadgroup in
threadgroup memory first, then added to global memory once per threadgroup.
So the low words would overflow only after 32,768 additions: 32,768
interactions of one atom, or 32,768 threadgroups (8 million interactions).
`bondedFixedToFloat` then adds the sums to the float force, shift-force and
energy buffers and zeroes them. It runs in the same command buffer as the
bonded kernel.

The bonded kernel adds to the non-bonded force buffer. Both kernels now add
their converted sums with plain float additions, so their order matters.
Without domain decomposition, bonded work runs in the non-bonded local
stream, and all Metal streams share one command queue (phase 5). So the GPU
runs the two in the order the host queues them, which is the same every run.

**LINCS.** One thread handles one constraint and adds its corrections to the
positions and velocities of its two atoms with float atomics. Atoms shared
by several constraints get several additions, in a different order each run.
Constraints that share an atom are coupled. The host puts coupled
constraints in one threadgroup, and lists them in each other's coupling
lists. With `-reprod`, each constraint writes its two corrections to
threadgroup memory. The constraint with the lowest index among those of an
atom then sums all the corrections to that atom: its own first, then in the
order of its coupling list. It adds the sum with a plain store. No atomics
are needed, and the order is the same every run. This happens three times
per step: the first correction, the rotational-lengthening iteration, and the
velocity correction.

**Virial.** LINCS and SETTLE sum the constraint virial over each threadgroup,
then add it to six global values with atomics. With `-reprod`, each
threadgroup writes its six sums to its own slot, and `reduceVirialSlots`
adds the slots in a fixed order. Leap-frog, coordinate scaling and the force
reduction have no atomics.

**One switch.** Phases 10 and 11 had a setter for each module.
`gmx::metal::setReproducible()` replaces them. mdrun calls it once, and all
Metal kernels read it when they build their pipelines. Scratch buffers for the
fixed-point sums and the virial slots are `metal::ScratchBuffer`s, which grow
on demand. They are `thread_local`, since each thread-MPI rank launches from
its own thread.

**The default kernels are unchanged.** Function constants select the mode.
With the mode off, the compiler drops the extra threadgroup arrays: LINCS
uses 6.9 KB of threadgroup memory either way, and the bonded kernel 0.5 KB.
With the mode on, they use 15.1 KB and 2.1 KB.

**Reproducibility.** Solvated lysozyme, 300 steps with everything on the GPU
(`-nb gpu -pme gpu -bonded gpu -update gpu`, LINCS on the protein, SETTLE on
the water, V-rescale and C-rescale coupling). Three `-reprod` runs gave
identical energy files and final coordinates. Three float runs gave three
different results.

**Validation.** `scripts/validate-metal.sh` adds a `-reprod` row under
each bonded and update case:

| Case | Bonded energy vs CPU (relative) | RMS relative force vs CPU | Identical |
|---|---|---|---|
| amber99sb-ildn | 3.2×10⁻⁶ (float: 3.2×10⁻⁶) | 9.5×10⁻⁷ | yes |
| charmm27 | 2.5×10⁻⁶ | 8.6×10⁻⁷ | yes |
| oplsaa | 1.7×10⁻⁶ (float: 1.7×10⁻⁶) | 9.6×10⁻⁷ | yes |

| Case (20 steps) | Max dx vs `-update cpu` (nm) | RMS dv/v | dP (bar) | Identical |
|---|---|---|---|---|
| water, SETTLE, C-rescale | 1.7×10⁻⁵ | 6.8×10⁻⁵ | 0.15 | yes |
| water, Parrinello-Rahman | 1.7×10⁻⁵ | 6.8×10⁻⁵ | 0.13 | yes |
| lysozyme, LINCS | 1.0×10⁻⁵ | 5.5×10⁻⁵ | 0.19 | yes |

These match the float GPU kernels in each case. A first version summed
bonded energies per SIMD-group straight into global memory, in units of
2⁻¹² kJ/mol. That gave errors of up to 1.2×10⁻⁵ against the CPU, so the
energies now go through threadgroup memory first, in units of 2⁻¹⁶.
The `-reprod` sections of phases 10 and 11 now pin `-update cpu`, as the
float sections do. Otherwise their step-0 pressure would include the GPU
constraint virial, which the update section checks. The 104 tests pass.

**Speed** (ns/day; median of 3 interleaved runs of 2000 steps, `-ntomp 6`,
`-notunepme`; M4 Pro). The machine was less loaded than during phase 11, so
only figures within this table compare:

| System | Float, all on GPU | `-reprod`, all on GPU | `-reprod`, update and bonded on CPU (phase 11) |
|---|---|---|---|
| 12k waters | 482.8 | 421.1 (0.87×) | 291.2 (0.60×) |
| 97k waters | 110.7 | 90.9 (0.82×) | 74.7 (0.68×) |
| Lysozyme, 102k atoms | 93.8 | 77.4 (0.82×) | 67.4 (0.72×) |

Bitwise-reproducible runs now cost 13–18% against the default float kernels,
down from 28–40% in phase 11's layout (phase 15 lowers this). Most of the cost is the fixed-point
non-bonded kernel (phase 9: 13–17% kernel time). With everything on the GPU,
the CPU no longer hides it.

**Limits.** Results repeat on the same machine, binary and settings, and do
not match other GPUs or the CPU bit for bit. With domain decomposition
(`-ntmpi` > 1), the bonded kernel runs in the non-local stream. Its order
against the non-bonded conversion is then still fixed by the single queue, but
multi-rank runs have not been tested for reproducibility (phase 14 did). Free-energy
perturbed pairs stay on the CPU.

## Phase 13 details

Phase 13 gives the free-energy non-bonded kernels of phase 7 a reproducible
mode, the last Metal GPU kernels without one (patch `0018`). `-nbfe gpu
-reprod` is no longer an error. As before, `-nbfe auto` keeps perturbed
pairs on the CPU, as upstream does, with or without `-reprod`.

**How it works.** `nbnxm_fep_kernel` runs one 32-wide SIMD-group per
perturbed i-atom. Each lane adds the force of its pair to the j-atom with
float atomics, and lane 0 adds the summed i-atom force, the shift force, the
energies and dV/dλ. With `-reprod`, a function constant switches this:

- **Forces** go into the non-bonded kernel's fixed-point force buffer
  (phase 10: two int32 words per component, in units of 1 and 2⁻¹⁶
  kJ/mol/nm, summed with integer atomics). `nbnxm_fixed_to_f` then adds them
  to the float forces and zeroes the buffer.
- **Energies, dV/dλ and the i-atom force** go to a slot per list entry,
  seven floats, written by lane 0 only. `nbnxm_fep_reduce` sums the slots in
  a fixed order, one threadgroup per output value. The shift force of each
  shift vector is the sum of the i-atom forces of the entries with that
  shift.
- **Foreign λ.** `nbnxm_fep_foreign_kernel` writes four values per λ to its
  own slot per entry, and the same reduction sums them.

The free-energy kernels run after the non-bonded kernel in the same stream.
They queue the kernel, the force conversion and the reductions as one
command buffer. So the free-energy forces and energies always land on top of
the non-bonded ones in the same order. The default kernels are unchanged,
because the function constant compiles the new paths out.

**Reproducibility.** The test system is phase 7's: 64 copies of the
"relative" test system, an asparagine with perturbed charges and LJ types in
water, 11,328 atoms. It uses soft-core, foreign λ and a triclinic box. For
300 steps with `-nb gpu -nbfe gpu`, three `-reprod` runs gave identical
energy files and final coordinates, with PME on the GPU and with reaction
field. Three float runs gave three different results each time.

**Validation.** `scripts/validate-metal.sh` has a new last section that
builds this system from the test data in the submodule. For PME (on the GPU)
and reaction field, it compares step 0 of `-nbfe gpu -reprod` with
`-nbfe cpu`: forces, LJ and Coulomb energies, dV/dλ and the foreign-λ energy
differences. It then requires two 20-step runs to repeat byte for byte. Both
pass:

| Case | LJ, Coulomb (relative) | dV/dλ (relative) | Foreign ΔH (relative to max) | RMS relative force | Identical |
|---|---|---|---|---|---|
| PME | 5.0×10⁻⁶ | 3.7×10⁻⁶ | 3.2×10⁻⁶ | 4.6×10⁻⁷ | yes |
| Reaction field | 5.0×10⁻⁶ | 1.2×10⁻⁶ | 7.1×10⁻⁷ | 4.1×10⁻⁷ | yes |

These are at the six digits the energy file prints. The float GPU kernel
gives the same figures. The whole script and the 104 tests pass.

**The virial, again.** The script does not compare the virial with the CPU.
On this system, both GPU free-energy kernels, float and `-reprod`, agree
with each other to 0.13 kJ/mol. But they differ from upstream's CPU
free-energy code in Vir-YY: by 291 kJ/mol (3%) with reaction field, and by
17 kJ/mol with PME. Running the non-bonded kernel on the CPU too
(`-nb cpu`) gives the CPU value, but that runs the same CPU free-energy
code, so it decides nothing. Phase 7 settled this on the small test boxes,
and the same check was repeated here on the large one. The check uses a copy
with flexible water and no constraints, so that the virial is the force
virial alone. It reruns the coordinates with y and the box scaled by
1 ± ε, which gives Ξ_yy = ½ dE/dε:

| Reaction field | Vir-YY (kJ/mol) |
|---|---|
| Finite difference, ε = 0.001 and 0.002 | −56,550 (both) |
| GPU, float and `-reprod` | −56,547.6 |
| CPU free-energy code (`-nbfe cpu` or `-nb cpu`) | −56,677.6 |

The energy file prints six digits, so the finite difference is good to about
25 kJ/mol. The GPU value is within that; the CPU value is 128 kJ/mol off. So,
as in phase 7, the GPU kernel is right, and upstream's CPU free-energy path
has the error. With PME, the difference is below what the finite difference
resolves.

**Speed** (ns/day; median of 3 runs of 2000 steps, energies every 100 steps,
`-ntomp 6`, `-notunepme`; M4 Pro; update on the CPU, which upstream requires
for perturbed constraints):

| Setup | Float, `-nbfe gpu` | `-reprod`, `-nbfe cpu` | `-reprod`, `-nbfe gpu` |
|---|---|---|---|
| Reaction field | 126.7 | 86.9 (0.69×) | 123.7 (0.98×) |
| PME on the GPU | 71.6 | 64.2 (0.90×) | 60.4 (0.84×) |

With reaction field, the free-energy pairs on the CPU were the critical path.
On the GPU, `-reprod` runs 1.42× faster than before, at 2% below the float
kernel. With PME, the GPU is the critical path, as phase 7 found: the 104³
grid costs more than the free-energy pairs. So moving them to the GPU only
adds GPU time, 6% here. This is why `-nbfe auto` keeps them on the CPU.

**Limits.** As in phase 12: results repeat on the same machine, binary and
settings; they do not match other GPUs or the CPU bit for bit; multi-rank runs
are untested. The kernels' own limits from phase 7 stay: no LJ-PME, Beutler
soft-core only (and, until phase 26, no changing λ).

## Phase 14 details

Phase 14 checks runs with more than one thread-MPI rank (`-ntmpi` > 1) on
the Metal backend, and fixes the one problem found (patch `0019`). Apple
Silicon Macs have one GPU, so every rank shares it.

**What already worked.** The ranks exchange halo coordinates, forces and
PME data through host memory. The Metal build compiles upstream's stubs for
GPU-direct halo exchange and PME–PP communication, so mdrun picks the
staged paths. All layouts tried ran and took the expected GPU paths:

- domain decomposition into 2 or 4 PP domains, with PME on the CPU;
- one PP rank with a separate PME rank on the GPU;
- 2 or 4 PP domains with a separate PME rank on the GPU;
- the update and constraints on the GPU in each of these, and bonded
  interactions on the GPU with domain decomposition.

mdrun's default on this build is one rank (`Using 1 MPI thread`).

**Correctness.** Two systems: the lysozyme fragment of the validation script
(3,775 atoms, dodecahedral box, LINCS) and a 7 nm water box (33,675 atoms,
SETTLE). Both used V-rescale and C-rescale coupling.

- **Step 0**, against one rank with everything on the CPU: the RMS relative
  force difference is at most 3.8×10⁻⁶ in every layout, and the pressure is
  within 0.04 bar. One GPU rank gives the same figures.
- **20 steps** with the update on the GPU, against one rank with
  `-update cpu`: positions within 1.2×10⁻⁵ nm and velocities within 7×10⁻⁵
  (RMS, relative), the same as one GPU rank. Domain decomposition can write
  a molecule in another periodic image, so positions are compared by
  minimum image.
- **`-reprod`, 300 steps, three runs each**, in five layouts on water and
  four on lysozyme (all on the GPU): identical energy files and final
  coordinates every time. The atoms move between domains during these runs,
  so redistribution is covered. Three float runs of the same layouts all
  differed.

`scripts/validate-metal.sh` has a new section that runs the update systems
in three layouts: two PP domains; a PP rank with a PME rank; and two PP
domains with a PME rank. It compares 20 steps with the single-rank CPU update
and requires `-reprod` runs to repeat byte for byte. All six rows pass, and
so does the rest of the script. The 104 tests pass.

**The problem: one queue for all ranks.** Phase 5 gave all of GROMACS'
device streams one Metal command queue, because waits between queues leave
the GPU idle. But the queue was global to the process, and thread-MPI ranks
are threads of one process. So every rank's work went into one queue, in the
order the ranks happened to submit it. With a separate PME rank, the GPU
could not run PME's FFTs next to the PP rank's non-bonded kernel, and each
rank's GPU work waited behind the other's. At 98k atoms with one PP and one
PME rank, the cycle accounting showed it: 32% of the time in "Wait PME GPU
gather" (the PME rank waiting for its own GPU work) and 24% in "Wait GPU NB
local" (the PP rank waiting for its non-bonded kernel).

**The fix.** The shared queue is now one per thread, that is one per rank.
Each rank creates all its streams on its own thread: a trace showed one
queue for one rank, and three for three ranks. The ranks share no device
buffers, so they need no ordering between them. Within a rank nothing
changes, so the in-order execution that `-reprod` relies on still holds.
The `-reprod` runs above give the same bytes before and after the change.
One-rank runs run the same code as before.

**Speed** (98,319 waters, ns/day, median of 13 interleaved runs of 2000
steps; M4 Pro). Another job used about six CPU cores throughout, so single
runs varied by up to ±20%. The ratios come from runs paired one after the
other, and the last column counts the pairs in which per-rank queues won:

| Layout | One queue | One queue per rank | Change | Faster in |
|---|---|---|---|---|
| 1 rank (6 threads) | 79.4 | 80.4 | — | 8 of 13 |
| PP rank + PME rank | 35.5 | 41.4 | 1.16× | 11 of 13 |
| 2 PP domains + PME rank | 30.6 | 41.7 | 1.36× | 12 of 13 |
| 2 PP domains, PME on the CPU | 38.9 | 31.4 | — | 7 of 13 |

The last row is within the noise: per-rank queues won 7 of 13 pairs.

**Use one rank.** Even with the fix, every multi-rank layout runs at about
half the speed of one rank on one GPU. Each extra rank splits the CPU
threads and adds host-memory copies, launches and waits ("Launch PP GPU
ops." takes 16–31% of a step), and there is no second GPU to gain from. A
GPU-direct halo exchange and PME–PP path would remove the copies but not the
rest. It would not make multi-rank runs faster than one rank, so it is not
done here. Multi-rank runs are correct, and reproducible with `-reprod`. They
are useful where a rank layout is needed for other reasons, for example to
match a run made elsewhere.

## Phase 15 details

Phase 15 makes `-reprod` cheaper. Its cost against the float kernels was
13–18% (phase 12), and most of it was the fixed-point non-bonded kernel.
That kernel adds each force component as two 32-bit integer words, a high
and a low word, so it issues six integer atomics per force where the float
kernel issues three. Phase 15 changes how they are issued, not the
format, in `nbnxm/metal/nbnxm_metal_kernels.metal`:

- **Lane-spread atomics** (`addForceFixedWord`). After the reduction over the
  i-atoms, all eight lanes of a j-atom hold its force. Before, one lane
  issued all six atomics in turn. Now six lanes each issue one word, so a
  SIMD-group adds the forces of its four j-atoms with one atomic
  instruction instead of six. The words, their rounding and the sums are
  the same as before: on its own, this gives the same bytes as phase 14.
- **One i-force addition per threadgroup.** Each of the two SIMD-groups used
  to add its own part of every i-atom's force. Now both write their part to
  threadgroup memory, and after a barrier each SIMD-group adds 4 of the 8
  i-clusters, the two parts summed in float in a fixed order. Each i-atom
  gets one fixed-point addition instead of two, again spread over lanes.

The result is still reproducible, but the second change rounds differently,
so **phase 15 `-reprod` output differs from phase 14's**: a run made with an
earlier build will not repeat bit for bit with this one. Accuracy is
unchanged (step-0 forces within 2.2e-6 RMS relative of the CPU, as before).

**Tried and dropped.** A 64-bit fixed-point format (units of 2^-20 kJ/mol/nm,
two words, with the carry out of the low word detected from the old value
the atomic returns) needs one atomic for most additions instead of two. It
was slower: 0.85–0.90× the speed of the old `-reprod` kernel end to end. A
likely cause is that atomics whose old value is used cost more than ones whose
result is discarded; this was not measured on its own. Folding
`nbnxm_fixed_to_f` into the kernel was not tried: it reads 8 bytes and
writes 4 per force component, about 1–3 MB per step here, a few percent of
the kernel.

**GPU time** of the non-bonded step (kernel plus `nbnxm_fixed_to_f`, µs per
step, from `GMX_METAL_TRACE`; median over steps, then over 4 interleaved
runs of 1000 steps; M4 Pro):

| System | Float | `-reprod`, phase 14 | `-reprod`, phase 15 | Phase 15 / 14 |
|---|---|---|---|---|
| 33,675 waters | 341 (8 runs) | 413 (+21%) | 374 (+10%) | 0.91× |
| 98,319 waters | 993 (8 runs) | 1175 (+18%) | 1048 (+5%) | 0.89× |

At 12,165 waters the GPU switched between two speeds from run to run, float
runs included (133–270 µs), so those numbers are not given.

**Speed** (ns/day, all on the GPU, median of 8 interleaved runs of 3000
steps). Another job used about 4–6 CPU cores throughout. The ratio is the
median over runs paired one after the other:

| System | Float | `-reprod`, phase 14 | `-reprod`, phase 15 | Phase 15 / 14 | Faster in |
|---|---|---|---|---|---|
| 33,675 waters | 193–196 | 160.6 | 161.7 | 1.04× | 5 of 8 |
| 98,319 waters | 83–88 | 69.1 | 74.4 | 1.10× | 7 of 8 |

The gain at 34k atoms is within the noise; at 98k it is not. Float runs
use the same code as before (the changes are behind the `kReproducible`
function constant). `validate-metal.sh` passes in full and the 104 tests
pass.

**Script fix.** `validate-metal.sh` used to send each command's output to
`NAME.log`, which is also the log mdrun writes for `-deffnm NAME`. The two
wrote over each other, so a failing mdrun's error message could be lost.
Command output now goes to `NAME.out`, and a failure prints its exit code.
Run the script with `--metal-gmx build/gromacs-mixed-metal/bin/gmx` to
test a build tree; its default is the installed `install-metal/bin/gmx`.

**Limits.** The free-energy kernel (`nbnxm_fep_metal_kernels.metal`) still
issues its fixed-point atomics one lane at a time. Free-energy pairs are
few, so this matters little. The remaining cost of `-reprod` is the second
word of every addition, about twice the atomic memory traffic of float.

## Phase 16 details

Hosted CI has never run the GPU code: GitHub's macOS runners expose only an
"Apple Paravirtual device", so every GPU test and `validate-metal.sh` skip
there (phase 6). Since 24 December 2026 the hosted runs have not started at
all: GitHub refuses them with "recent account payments have failed or your
spending limit needs to be increased". Phase 16 adds CI that runs on a real
Apple GPU, on a Mac registered as a self-hosted runner. It changes no
GROMACS code, so there is no new patch.

- `scripts/ci-gpu.sh` does the whole pass: host check (Apple Silicon, a real
  GPU, the tools), the patch series applied to the pinned GROMACS commit, the
  standalone `metal/` build and tests, the GROMACS Metal build, all 104 test
  binaries, and `validate-metal.sh`. A missing GPU fails instead of skipping.
  Run by hand, it does the same.
- Builds are incremental. The patched tree is made in a scratch worktree
  and synced into a kept source tree by content (`rsync --checksum`, without
  copying times), so only files that changed get a new time. With times
  copied, every file would look new and everything would rebuild.
- `.github/workflows/gpu.yml` runs the script on a runner labelled
  `self-hosted, macOS, ARM64, metal-gpu`. It runs only when the repository
  variable `METAL_GPU_RUNNER` is `true`, so pull requests do not wait for a
  runner that does not exist. It refuses pull requests from forks, which
  would otherwise run their code on your Mac. A failed run uploads its logs.
- `ci.yml` (hosted) can now be turned off with the variable
  `HOSTED_MACOS_CI` set to `false`.
- `scripts/build.sh` gained `--src` and `--build-dir`.

Setting up the runner is in [ci-self-hosted.md](ci-self-hosted.md).

**Tested** on this Mac (M4 Pro) by running the script by hand. The workflow
itself has not run, because no runner is registered yet:

| Run | Source files rewritten | Time | Result |
|---|---|---|---|
| Cold, empty folder | 8,708 | 4 min 24 s | 4 + 104 tests pass, validation passes |
| Nothing changed | 0 | 80 s | same |
| One kernel file changed (throwaway patch) | 1 | 80 s (15 build steps) | same |

Most of a warm run is the tests (about 30 s) and the validation (35–40
s). A second run started while one was going was refused, and the first ran
on. The validation uses the Metal build for both sides, with `-nb cpu` for
the CPU reference, so the job needs only one build.

## Phase 17 details

Every host↔device copy used to go through a staging buffer made for that
copy. A host-to-device copy allocated one and copied the host data into it
on the CPU when the copy was enqueued. A device-to-host copy blitted into
one and copied it out on the CPU when the host synchronized. With update on
the CPU, coordinates go to the GPU twice per step and forces come back
once, so each step paid for three buffer allocations and about three times
the coordinate array in CPU copies. In a 1000-step trace at 12,165 atoms the
device-to-host copies alone cost 103 ms of host waiting and copying.

Phase 17 (`gpu_utils/`, patch `0021`) removes both CPU copies for pinned
memory:

- `pmalloc` (which `HostVector` uses with `PinningPolicy::PinnedIfSupported`)
  now returns page-aligned memory wrapped in a no-copy `MTLBuffer`
  (`newBufferWithBytesNoCopy`). GROMACS already pins the arrays that move
  every step: in the traced runs below, every copy was to or from pinned
  memory.
- A copy whose host range is in such a buffer is one blit straight from or
  into that memory: no staging buffer, no CPU copy, nothing left to do when
  the host synchronizes.
- The semantics become those of CUDA pinned memory: an asynchronous copy
  reads or writes the host memory when the GPU runs it, not when it is
  enqueued. GROMACS' GPU code is already written for that.
- Memory freed while a command buffer still uses it is released by the
  buffer's deallocator when that command buffer completes.
- Copies to or from other memory, and ranges that are not 4-byte multiples,
  keep the staging path. `GMX_METAL_NO_ZERO_COPY=1` turns the new path off.
- `isHostMemoryPinned` now reports these buffers, so the pinned-memory
  checker tests and the manual pinning test in `gpu_utils-test` run on
  Metal too.

The device buffers stay separate from host memory, so the GPU blit between
the two remains (about 20–30 µs per coordinate copy at these sizes). Having
the kernels read host memory directly would remove it, but each device
buffer would then have to alias its host array, which GROMACS' data layout
does not provide.

**Trace** (12,165 atoms, update on the CPU, 1000 steps): all 2,103
host-to-device and 1,168 device-to-host copies took the direct path, and
the 1,168 "host copy" waits (103 ms) are gone.

**Speed** (ns/day, the same binary with `GMX_METAL_NO_ZERO_COPY=1` and
without, 10 interleaved pairs of 2000-step runs, non-bonded and PME on the
GPU; M4 Pro). Another job used about 5 CPU cores throughout and runs varied
up to 2× from one to the next, so read the ratio, the median over pairs,
and how often the new path won rather than the absolute speeds:

| System | Update | Staging | Zero-copy | Ratio | Faster in |
|---|---|---|---|---|---|
| Lysozyme, 3,775 atoms | CPU | 200 | 204 | 1.03× | 9 of 10 |
| Lysozyme, 3,775 atoms | GPU | 257 | 298 | 1.13× | 9 of 10 |
| Water, 12,165 atoms | CPU | 119 | 150 | 1.13× | 10 of 10 |
| Water, 12,165 atoms | GPU | 251 | 290 | 1.12× | 9 of 10 |
| Water, 33,675 atoms | CPU | 92 | 119 | 1.27× | 10 of 10 |
| Water, 33,675 atoms | GPU | 193 | 188 | 1.02× | 7 of 10 |

The gains are larger than the CPU copies alone would explain, probably
because, on a loaded CPU, the allocations and copies delayed the thread that
launches the next GPU work. That was not measured on its own. With update
on the GPU, coordinates and forces stay on the GPU between search steps, so
less is gained there; the gains at the two smaller sizes may be partly
noise. `validate-metal.sh` passes in full, every `-reprod` case still
repeats bit for bit, and the 104 tests pass, as does `gpu_utils-test` with
`GMX_METAL_NO_ZERO_COPY=1`.

**Memory.** Each pinned allocation is rounded up to whole 16 KiB pages, so
a small pinned array (an energy output, say) takes 16 KiB. How much this
adds in total was not measured.

## Phase 18 details

Every clear, copy and event marker used to be a Metal command buffer of its
own. With update on the CPU, a step at 12,165 atoms had 18.8 of them, and
each costs the GPU time to start. In phase 17's trace (1000 steps):

- 3,881 markers. Each was an empty command buffer that only signalled a
  shared event, and each left the GPU idle for about 19 µs, 52 ms in all,
  although it had been committed in time.
- 3,250 clears and 2,103 host-to-device copies. Most come right before the
  kernel that uses them.
- When the GPU was idle, a command buffer started about 70 µs after it
  was committed.

Phase 18 (`gpu_utils/metal_runtime.mm`, patch `0022`) changes two things:

- **Batching.** Clears and asynchronous host-to-device and device-to-device
  copies are encoded into the stream's open command buffer. The next kernel
  launch is encoded into it too and commits it, so kernels are never held
  back. Anything the host or another queue may wait for commits the open
  command buffer first: markers, stream synchronization, device-to-host
  copies, synchronous copies, and operations with a timing event.
- **Markers without a command buffer.** All streams of a rank share one
  queue (phases 5 and 14), where a GPU wait between streams is not needed.
  A marker now records the last command buffer committed, and the host waits
  for that. Only a wait from another queue (another rank's) signals the
  shared event, when it is enqueued. With `GMX_METAL_MULTI_QUEUE` markers
  keep their own signalling command buffer.

`GMX_METAL_NO_BATCHING=1` turns both off. A `DeviceEvent` now tracks
whether it is marked on its own, since a marker may have no command buffer.

**Command buffers** per step at 12,165 atoms, update on the CPU: 18.8 before,
10.7 after. No marker command buffers are left, and 23 clears in 1000 steps
still ran alone. One coordinate copy per step now shares a command buffer
with `nbnxm_x_to_xq`. The other is batched with three clears, but a marker
commits that command buffer before the PME kernel that follows, so the two
stay apart. The force copy to the host still runs on its own (1,168 in 1000
steps), because nothing that it could join is waiting when it is enqueued.

**Speed** (ns/day, the same binary with `GMX_METAL_NO_BATCHING=1` and
without, 10 interleaved pairs of 2000-step runs, non-bonded and PME on the
GPU; M4 Pro). As in phase 17, another job used 1–8 CPU cores and runs varied
up to 2×, so read the ratio, the median over pairs, and how often the new
path won:

| System | Update | Off | On | Ratio | Faster in |
|---|---|---|---|---|---|
| Lysozyme, 3,775 atoms | CPU | 213 | 227 | 1.10× | 8 of 10 |
| Lysozyme, 3,775 atoms | GPU | 361 | 458 | 1.23× | 10 of 10 |
| Water, 12,165 atoms | CPU | 160 | 179 | 1.06× | 6 of 10 |
| Water, 12,165 atoms | GPU | 301 | 412 | 1.30× | 10 of 10 |
| Water, 33,675 atoms | CPU | 125 | 134 | 1.01× | 6 of 10 |
| Water, 33,675 atoms | GPU | 203 | 234 | 1.13× | 10 of 10 |

With update on the GPU the step is a chain of GPU work with few host waits,
so each command buffer and marker removed is time the GPU no longer spends
idle. With update on the CPU the GPU waits for the CPU every step, and the
gain is within the noise except at the smallest size.

`validate-metal.sh` passes in full, with every `-reprod` case repeating bit
for bit, both by default and with `GMX_METAL_MULTI_QUEUE=1`. The 104 tests
pass, and `gpu_utils-test` passes with `GMX_METAL_MULTI_QUEUE=1`.

**Limits.** The roughly 70 µs from commit to start when the GPU is idle
is unchanged: batching cannot help the first command buffer after a host
wait. Each kernel launch is still its own command buffer; merging launches
would hold kernels back until a later point, which this phase avoids.

## Phase 19 details

`GMX_METAL_TRACE=<file>` (phase 5) records every command buffer and host
wait. Phases 5, 9, 15, 17 and 18 each read their traces with throwaway
scripts. Phase 19 adds one kept in the repository, `scripts/metal-trace.py`
(Python standard library only). It changes no GROMACS code, so there is no
new patch.

```bash
GMX_METAL_TRACE=run.tsv gmx mdrun -s topol.tpr -nb gpu -pme gpu
scripts/metal-trace.py summary run.tsv [--skip 0.1] [--steps N] [--top 15]
scripts/metal-trace.py compare before.tsv after.tsv
```

`summary` prints:

- The number of command buffers, and how many per step. Steps are counted
  as non-bonded kernel launches unless `--steps` is given.
- The span, the GPU busy time (the union of the command buffers' GPU
  intervals) and the idle percentage, in all and per step.
- GPU time per label: count, total, mean, median and share. Byte counts are
  dropped and repeats counted, so a phase-18 batch reads
  `clear×3+copy H2D pinned`. Command buffers can overlap on the GPU, so the
  share is each label's part of the summed GPU time, not of the busy time.
- GPU idle time before each label, split two ways. **GPU-side** gaps come
  before a command buffer that was committed before the GPU got to it: the
  cost of starting a command buffer, which phase 18 cut. **Late** gaps come
  before one committed after the GPU went idle; the tool counts the time
  from commit to start, the launch latency that is left.
- Host waits by kind: how many, the total time waited, and the mean time
  from the end of the GPU work to the host resuming.

The first 10% of command buffers are skipped as warm-up (`--skip`).

`compare` prints two traces' span, busy and idle time and command buffers per
step, and each label's GPU time and count per step, side by side.

**An example of what it shows.** Comparing the two 12,165-atom traces of
phase 18 (phase 17 build, then phase 18 build; update on the CPU):

| Per step | Phase 17 | Phase 18 | Ratio |
|---|---|---|---|
| Span | 1229 µs | 796 µs | 0.65× |
| GPU busy | 839 µs | 579 µs | 0.69× |
| GPU idle | 390 µs | 218 µs | 0.56× |
| Command buffers | 18.8 | 10.7 | 0.57× |
| `nbnxm_kernel` | 505 µs | 352 µs | 0.70× |
| `fftLinesKernel×3` (2 per step) | 633 µs | 439 µs | 0.69× |

Phase 18 did not change any kernel, yet every kernel took 0.70× the time
in the second trace. The GPU most likely ran at a higher clock in that
run. So a single pair of traces cannot measure a change like phase 18's.
That is why phases 17 and 18 measured speed by switching the new path off
and on in the same binary over interleaved runs, and why per-kernel times
are worth checking before trusting a ratio of spans.

**Tested** on the traces of phases 14, 17 and 18, a missing file, a file that
is not a trace, and a trace with no command buffers (each of the last three
exits with a message).

## Phase 20 details

Phase 20 set out to put PME's spread, FFT, solve and gather into one command
buffer. The phase 19 trace tool showed this would gain almost nothing. At
12,165 atoms the GPU was idle before the FFT, solve and gather command
buffers for 1.2 ms in 900 steps with update on the GPU (1.7 ms with update
on the CPU): about 1.4 µs per step, 0.2%. Command buffers that are already
queued start within about a microsecond of each other.

**Where the idle time is.** With update on the GPU, the GPU was idle for 35%
of the span. In 326 of 900 steps it sat idle before the PME spread kernel,
about 72 µs each time. The steps before those end with a small device-to-host
copy that the host waits for:

1. The GPU finishes the copy.
2. The host resumes 57–74 µs later (the trace's "late wake").
3. The host commits the next step's spread about 65 µs after that.
4. The GPU starts it about 60 µs after the commit.

So most of the cost is the wait itself returning late.

**How late each kind of wait returns.** A standalone Metal test on the M4
Pro, measured from the end of a command buffer's GPU work to the host
noticing, median of 300:

| Host notices by | Median | p10–p90 |
|---|---|---|
| `waitUntilCompleted` | 77 µs | 66–85 µs |
| spinning on a shared-event value signalled at the end | 49 µs | 48–52 µs |
| spinning on a word a blit writes at the end | 27 µs | 26–30 µs |

The blit word is fastest. But encoder order inside a command buffer is not
documented as a guarantee for work that shares no resources, while an
event's signal is documented to come after all of the command buffer's work.
Phase 20 uses the event. Neither the signal nor the blit adds measurable GPU
time (47.1–47.6 µs for a 47.4 µs command buffer).

**Command buffers finish out of order.** In a second test, a short command
buffer committed after a long independent one started before the long one
ended in 200 of 200 tries, and its event signal arrived while the long one
was still running. A later command buffer's signal therefore says nothing
about earlier ones. Completion status is in order, though: an empty command
buffer never completed before the long one before it (0 of 200). So the
waits GROMACS relied on before this phase, which wait for the completion of
the last command buffer, were sound.

**The change** (`gpu_utils/metal_runtime.mm`, patch `0023`):

- Every command buffer signals its own completion value at its end, on a
  ring of 256 events per stream (more than the 64 command buffers a queue
  can have in flight, so a slot is never reused while it is pending).
- A host wait spins until every command buffer up to the one it waits for
  has signalled. After `GMX_METAL_SPIN_US` microseconds (default 5000; `0`
  turns spinning off) it falls back to `waitUntilCompleted` on that command
  buffer, which is in order.
- Stream synchronization, markers, synchronous copies, the landing of staged
  device-to-host copies, and the readiness queries all go through this.
- In a `GMX_METAL_TRACE` trace, a wait that had to block is labelled
  `host wait, blocked` (or `host sync, blocked`). The GPU end time of the
  command buffer waited for is read when the trace is written, since a wait
  can end on its signal before the command buffer is marked complete.

A first version signalled one event per stream with increasing values, and
waited for the value to reach the one of the command buffer waited for. The
out-of-order test showed that was wrong, and it was replaced before any
measurements were kept.

**Trace** (1000 steps, update on the GPU; host waits ending in spinning, mean
time from GPU end to host resuming):

| System | Before | After | Waits that blocked (of 645 after warm-up) |
|---|---|---|---|
| 12,165 atoms | 57 µs (`host wait`), 70 µs (`host sync`) | 41 µs, 36 µs | 0 |
| 33,675 atoms | 60 µs, 74 µs | 38 µs, 33 µs | 0 (1 during start-up, a 5 ms wait) |

**Speed** (ns/day, the same binary with `GMX_METAL_SPIN_US=0` and without,
10 interleaved pairs of 2000-step runs, non-bonded and PME on the GPU; M4
Pro). Another job used about 8 CPU cores throughout, so read the ratio, the
median over pairs, and how often spinning won:

| System | Update | Blocking | Spinning | Ratio | Faster in |
|---|---|---|---|---|---|
| Lysozyme, 3,775 atoms | CPU | 206 | 217 | 1.05× | 7 of 10 |
| Lysozyme, 3,775 atoms | GPU | 331 | 330 | 0.98× | 5 of 10 |
| Water, 12,165 atoms | CPU | 141 | 153 | 1.08× | 8 of 10 |
| Water, 12,165 atoms | GPU | 283 | 372 | 1.23× | 10 of 10 |
| Water, 33,675 atoms | CPU | 116 | 126 | 1.05× | 6 of 10 |
| Water, 33,675 atoms | GPU | 214 | 224 | 1.03× | 7 of 10 |

Only the 12,165-atom run with update on the GPU gained clearly. The others
are within the noise, and the smallest system with update on the GPU did not
gain at all. With most cores busy, a spinning thread competes with mdrun's
own OpenMP threads and with the other job, which may cancel the gain;
that was not measured on its own. On an idle machine the result may differ.

`validate-metal.sh` passes in full, with every `-reprod` case repeating bit
for bit, both by default and with `GMX_METAL_MULTI_QUEUE=1`. The 104 tests
pass, and `gpu_utils-test` passes with `GMX_METAL_SPIN_US=0`.

**Limits.**

- Spinning keeps one CPU core busy for up to 5 ms per wait. That is the
  thread that would otherwise sleep in the wait, but on a fully loaded CPU
  it competes with other work. `GMX_METAL_SPIN_US` sets the limit.
- The remaining ~35–40 µs is the time the event signal takes to reach the
  host. The blit word would save about 20 µs more, if Metal guaranteed that
  ordering.
- The ~60 µs from commit to GPU start is unchanged.

## Phase 21 details

**The question.** With `GMX_METAL_MULTI_QUEUE=1`, a stream that waits for another
stream's marker on the GPU waited for one shared-event signal, encoded in an
empty command buffer committed after the marked work. Phase 20 found that
command buffers on one queue overlap and can signal out of order. Metal
documents a signal as coming after its own command buffer's work, not after
earlier command buffers. So nothing documented made that wait cover the
earlier work.

**What the GPU does.** A standalone test on the M4 Pro, 200 tries per case:

- Queue A runs a long kernel that writes a flag at its end.
- Queue A then signals in one of four ways.
- Queue B waits for the signal and copies the flag.

| Signal on queue A | Stale flags read by queue B |
|---|---|
| empty command buffer right after the long one | 0 |
| the long command buffer itself, at its end | 0 |
| empty command buffer after a short independent one | 0 |
| the short independent one (which ran during the long one in 200 of 200) | 0 |
| no wait at all (control) | 200 |

Even when a later command buffer signalled while the long one was still
running, which the host can see (phase 20), queue B did not start until the
long one ended. On this GPU, waits on other queues are evidently released in
the signalling queue's completion order. Metal does not document this, so it
may differ on other chips or OS versions.

**The change** (`gpu_utils/metal_runtime.mm`, patch `0024`):

- A wait from another queue now waits, in one command buffer, for the
  completion event of every command buffer committed up to the marker that
  has not signalled yet. Each command buffer has had its own completion
  event since phase 20. This relies only on the documented ordering.
- When all of them have finished, no command buffer is committed.
- Markers no longer commit a command buffer in multi-queue mode either. As
  on a rank's shared queue, they record the stream's position: its last
  command buffer for host waits, and the count of command buffers committed
  for GPU waits. `GMX_METAL_NO_BATCHING=1` still commits an empty marker
  command buffer.
- The stream's single shared event and `Marker::value` are gone.
- Waits show in a trace as `wait N`, where N is the number of events waited
  for.

**Trace** (12,165 atoms, 1000 steps, update on the GPU, multi-queue):

- Phase 20 committed 3,952 waits and 3,446 marker command buffers.
- Phase 21 commits 3,167 waits: 82 for one event, 1,336 for two, 1,317 for
  three, 431 for four and one for five. It commits no marker command
  buffers.
- Command buffers per step fell from 20.8 to 15.8.

**Speed** (ns/day, the phase 20 binary and this one, both with
`GMX_METAL_MULTI_QUEUE=1`, 10 interleaved pairs of 2000-step runs,
non-bonded and PME on the GPU; another job loaded the CPU throughout, so the
means are noisy):

| System | Update | Phase 20 (mean) | Phase 21 (mean) | Ratio (median of pairs) | Faster in |
|---|---|---|---|---|---|
| Lysozyme, 3,775 atoms | CPU | 189 | 198 | 1.11× | 8 of 10 |
| Lysozyme, 3,775 atoms | GPU | 192 | 205 | 1.05× | 8 of 10 |
| Water, 12,165 atoms | CPU | 167 | 153 | 1.07× | 7 of 10 |
| Water, 12,165 atoms | GPU | 169 | 141 | 1.02× | 5 of 10 |
| Water, 33,675 atoms | CPU | 88 | 93 | 1.02× | 8 of 10 |
| Water, 33,675 atoms | GPU | 124 | 113 | 1.04× | 8 of 10 |

For the 12,165-atom runs, and the 33,675-atom run with update on the GPU,
the mean and the median ratio disagree: a few slow runs dominate the mean.
Read this as no slowdown, with any gain within the noise. The default,
single-queue mode of one rank is unchanged, since its streams wait for each
other without GPU waits.

`validate-metal.sh` passes in full, with every `-reprod` case repeating bit
for bit, both by default and with `GMX_METAL_MULTI_QUEUE=1`. The 104 tests
pass. `gpu_utils-test` passes with `GMX_METAL_MULTI_QUEUE=1`, alone and
together with `GMX_METAL_NO_BATCHING=1` or `GMX_METAL_SPIN_US=0`.

**Limit.** If a command buffer fails before its completion signal, a wait on
another queue may never be released. Before, the signal came from a later
command buffer. Whether Metal still runs the signal of a failed command
buffer was not tested.

## Phase 22 details

**Profile.** Phase 22 set out to cut the host's time per step. `sample`
(macOS's sampling profiler) ran on `mdrun` for 8 s: 12,165 atoms, update
on the GPU, non-bonded and PME on the GPU. It found 64% of the main
thread's samples in one place:

```
do_force → gpu_wait_finish_task → gpu_try_finish_task
  → metal::timingEventMilliseconds → -[MTLCommandBuffer waitUntilCompleted]
```

The non-bonded wait itself already spun on the completion event (phase 20).
But GPU timings were on by default on Metal, as on OpenCL. Reading the
kernel's time needs the command buffer's `GPUStartTime` and `GPUEndTime`,
which Metal gives only once the command buffer is complete. So each step
went back to a blocking wait.

**When the host sees "complete".** The phase 20 latency test was extended,
with medians of 300 on the M4 Pro, from the end of the GPU work:

| Host sees | Median |
|---|---|
| the completion event's value (spinning) | 49 µs |
| `waitUntilCompleted` return | 74 µs |
| `status` reach completed (spinning on it) | 71 µs |
| `status` reach completed, spinning after the event | 72 µs |

Spinning on the status does not help: Metal itself marks the command buffer
complete about 70 µs after the GPU ends. Timing reads therefore cost about
25 µs more per step than the wait they follow, plus a blocking wake-up.

**Tried and dropped: reading the times later.** One version kept each
incomplete timing command buffer and read it at a later step. The totals
were unchanged (8.27 s against 8.45 s of GPU time over 40,000 steps). But
GROMACS files each read under the current step's kind: "Nonbonded F+ene
k." rose from 0.26 to 1.07 ms per step, because energy steps picked up the
previous step's force-only time. A misleading table is worse than none.

**The change** (`gpu_utils/gpu_utils.cpp`, patch `0025`): GPU timings are
off by default on Metal, as GROMACS already does for CUDA and SYCL.
`GMX_ENABLE_GPU_TIMING=1` turns them on, with exact, blocking reads as
before. Without it, the log has no "GPU timings" table; `GMX_METAL_TRACE`
and `scripts/metal-trace.py` (phase 19) give per-kernel GPU times without
slowing the run.

After the change, the same profile has 73% of the main thread spinning in
`waitMarker` (waiting for the step's velocities) and 4% in the PME
synchronization. The host now mostly waits for the GPU. What is left of
the host's own work is about a fifth of the step, spread over force setup,
the update and `compute_globals`, with no single large item.

**Speed** (ns/day, the same binary with `GMX_ENABLE_GPU_TIMING=1` and
without, 10 interleaved pairs of 2000-step runs, non-bonded and PME on the
GPU; another job used about 8 CPU cores throughout):

| System | Update | Timing on | Timing off (new default) | Ratio (median of pairs) | Faster in |
|---|---|---|---|---|---|
| Lysozyme, 3,775 atoms | CPU | 219 | 228 | 1.02× | 6 of 10 |
| Lysozyme, 3,775 atoms | GPU | 347 | 366 | 1.06× | 7 of 10 |
| Water, 12,165 atoms | CPU | 155 | 154 | 0.96× | 4 of 10 |
| Water, 12,165 atoms | GPU | 348 | 404 | 1.13× | 9 of 10 |
| Water, 33,675 atoms | CPU | 123 | 120 | 0.98× | 5 of 10 |
| Water, 33,675 atoms | GPU | 221 | 239 | 1.09× | 9 of 10 |

With update on the GPU, the host waits for the GPU every step, so the
timing read was on the critical path. With update on the CPU, the host has
its own work while the GPU runs, and no change shows beyond the noise.

`validate-metal.sh` passes in full, with every `-reprod` case repeating bit
for bit. The 104 tests pass, and the mdrun, non-bonded, Ewald and GPU
utility tests also pass with `GMX_ENABLE_GPU_TIMING=1`.

**Still open.** The late PME spread from phase 20 remains: in 324 of 900
steps the GPU waits about 53 µs for its commit (17 ms in all, 4% of the
run). That time is the host's own work between the end-of-step wait and the
next step's launches.

## Phase 23 details

**The risk.** Since phase 20, host waits spin on each command buffer's
completion event, and since phase 21, waits from another queue wait for
those events on the GPU. If a command buffer failed before reaching its
signal:

- a host wait would spin until its limit for nothing;
- the failed command buffer would stay first in the stream's list of
  command buffers in flight, so readiness queries would never report ready;
- a wait on another queue might never be released.

**What makes a command buffer fail?** A standalone test on the M4 Pro
committed a command buffer meant to fail, a healthy one after it on the
same queue, and a wait for the first one's signal on another queue:

| Failure tried | Result |
|---|---|
| a kernel writing 1 TiB past the end of a buffer | completed, no error; every signal arrived |
| a kernel using a buffer whose memory was purged | completed, no error; every signal arrived |
| a kernel that never ends | not stopped by the system within 120 s; freed when the process was killed |

So no failed command buffer could be produced on this Mac. A GPU fault
showed instead as a kernel that never ends, and every wait behind it waited
for ever. That was already true before phase 20: `waitUntilCompleted` waits
for ever too. After the process was killed, the GPU worked normally and
its utilization was back at its usual background level.

**The change** (`gpu_utils/metal_runtime.mm`, patch `0026`):

- A command buffer counts as finished when it has signalled or when its
  status is completed or error. An error is reported as before, with the
  error Metal gives.
- Every host wait gives up after `GMX_METAL_WAIT_TIMEOUT_S` seconds
  (default 60; `0` waits for ever) and stops mdrun with an error naming the
  wait and the status of the command buffer it waited for:

  ```
  A Metal GPU wait (host sync) has not finished after 60 s; the command
  buffer waited for is committed. The GPU is probably stuck in a kernel, or
  waiting on another queue for work that failed. Set
  GMX_METAL_WAIT_TIMEOUT_S to wait longer (0: no limit).
  ```

- `waitUntilCompleted` cannot time out, so the blocking fallback after
  spinning, the timing reads (`GMX_ENABLE_GPU_TIMING=1`) and the trace
  writer now poll the status with 20 µs sleeps. Spinning is unchanged.
  With `GMX_METAL_SPIN_US=0`, every wait now polls.

**Tested.**

- The message above, with the limit set to 1 µs and spinning off: mdrun
  stopped at its first host wait with exit status 1. With the limit off,
  the same run finished.
- `validate-metal.sh` passes in full, with every `-reprod` case repeating
  bit for bit, by default and with `GMX_METAL_MULTI_QUEUE=1`.
- The 104 tests pass. `gpu_utils-test` passes with
  `GMX_METAL_MULTI_QUEUE=1`, `GMX_METAL_SPIN_US=0` (alone and with
  multi-queue), and `GMX_ENABLE_GPU_TIMING=1`.
- Not tested: a command buffer that really fails, since none could be made
  to; and a stuck kernel inside mdrun, which would need a fault in a
  GROMACS kernel.

**Speed** (ns/day, phase 22 and this binary, interleaved pairs of
2000-step runs; another job loaded the CPU): within the noise. Median ratios
of 5 pairs were 0.95–1.08×. The one below 1, lysozyme with update on the
GPU (0.95×, 1 of 5 faster), was 1.03× and 6 of 10 faster when run again
with 10 pairs.

## Phase 24 details

**Where the late PME spread comes from.** Phase 20 left the GPU idle before
the PME spread kernel in 324 of 900 steps at 12,165 atoms with update on the
GPU. A new trace of the phase 23 build showed that these steps come in pairs
every 5 steps, and that each gap is about 144 µs, not 53 µs: 47 ms of a
350 ms span, 13% of the run. Phases 20 and 22 counted only the time from
the commit to the GPU start.

The water test systems set `tau-t = 0.1` and `tau-p = 2`, and leave `nsttcouple`
and `nstpcouple` at their defaults, which GROMACS sets to 10 and 25. mdrun
communicates globals every 5 steps, the largest common divisor of
`nstcalcenergy` (100), `nsttcouple` and `nstpcouple`. Leap-frog needs the
kinetic energy at two half steps, so the step before each such step computes
the half-step kinetic energy too. On both steps, with update on the GPU, mdrun
copies the velocities to the host, waits for them, and runs compute_globals
before it launches the next step. PME spread is already the first GPU work of
each step, so it cannot be launched any earlier. Each gap at 12,165 atoms:

| Part | Mean |
|---|---|
| host notices the velocity copy has finished (phase 20 spin) | 52 µs |
| host work up to the next step's first commit, mostly compute_globals | 44 µs |
| from that commit to the GPU starting it | 49 µs |

**What can't be shortened.** A standalone test on the M4 Pro (median of 200,
small blit command buffers):

| How the work reaches an idle GPU | Commit or signal → GPU start |
|---|---|
| plain commit | 43–57 µs |
| committed earlier behind a command buffer waiting on a shared event, which the host then signals | 44–64 µs |
| plain commit while another queue keeps the GPU busy | 45.5 µs (47.8 µs with it idle) |

So committing the next step's work early behind an event would not help: the
GPU takes as long to react to the signal as to the commit. The host-side
kinetic-energy loop takes 14 µs for 12,165 atoms on a performance core in a
standalone test, but 28–66 µs on an efficiency core, and mdrun's cycle table
showed 32–92 µs per call, with 1 to 6 threads, while another job kept about 7
of the 10 performance cores busy.

**How much the gaps cost.** The 33,675-atom water system with
`nsttcouple = nstpcouple = 100`, so that globals are communicated every 100
steps, ran at 291 ns/day against 245 for the default 10 and 25 with update
on the GPU: 1.19× faster (median of 5 interleaved pairs). That is the most removing the gaps could give.

**The change** (`mdrun/md.cpp`, patch `0027`). Of the two steps in each
pair, the first, the step before the communication step, computes only the
half-step kinetic energy. Nothing reads it until compute_globals at the end
of the next step, which averages the two half steps. On that step mdrun now
starts the velocity copy but doesn't wait for it, and launches the next step
straight away. Right after do_force() has launched the next step's GPU work,
it waits for the copy, which has finished by then, and runs compute_globals
for the previous step, with the same step number and flags as before. The
host's kinetic-energy sum now runs while the GPU computes forces.

- The arithmetic and its inputs are unchanged, so results are bitwise the
  same as before.
- The deferral is used only when nothing can read or change the kinetic
  energy or the host velocities in between, and nothing can change the atom
  order. It applies only with update on the GPU and one domain. It is not
  used with replica exchange, multiple simulations, free energy, simulated
  tempering, shells, box deformation or MD graphs. It is
  also not used when the step itself computes energies, the virial, pressure
  coupling, COM removal or inter-simulation signals, when it is the last
  step, or when the next step is a search step.
- `GMX_METAL_NO_DEFERRED_EKIN=1` turns it off. Only the Metal build
  (`GMX_GPU_METAL`) uses it; CUDA and SYCL builds are unchanged.

The communication step itself still waits. Its compute_globals also sets the
stop and checkpoint signals that the next step reads before do_force(). On
energy steps its results are written out in the same step, and on
pressure-coupling steps they scale the box and coordinates before the next
step's forces.
Deferring it would change when a stop or checkpoint takes effect, so it is
left as it is.

**Trace** (12,165 atoms, update on the GPU, 1000 steps, single runs on a
loaded CPU):

| | Phase 23 | Phase 24 |
|---|---|---|
| steps with the GPU idle before PME spread | 324 of 900 | 180 of 900 |
| GPU idle time before them | 46.7 ms | 26.2 ms |
| GPU idle share of the span | 24.5% | 20.9% |
| span per step | 388 µs | 336 µs |

The remaining 180 are the communication steps, one in every 5.

**Speed** (ns/day, the same binary with `GMX_METAL_NO_DEFERRED_EKIN=1` and
without, 10 interleaved pairs of 2000-step runs, non-bonded, PME and update
on the GPU; another job used about 7 CPU cores throughout):

| System | Deferral off | Deferral on | Ratio (median of pairs) | Faster in |
|---|---|---|---|---|
| Lysozyme, 3,775 atoms | 312 | 342 | 1.09× | 7 of 10 |
| Water, 12,165 atoms | 335 | 419 | 1.19× | 10 of 10 |
| Water, 33,675 atoms | 222 | 241 | 1.07× | 10 of 10 |

With update on the CPU nothing changes: the deferral is used only with
update on the GPU.

**Tested.**

- `validate-metal.sh` passes in full, with every `-reprod` case repeating
  bit for bit, by default and with `GMX_METAL_MULTI_QUEUE=1`.
- The 104 tests pass.
- Under `-reprod`, with the deferral on and off, these give bit-identical
  final coordinates and energy files: 1000 steps of the 12,165-atom water;
  1003 steps, so that the last step is not a communication step; 1000 steps
  of lysozyme; and a 502-step run that writes a checkpoint, then a
  continuation from it to step 1000.
- Patches 0001–0027 recreate the submodule exactly.

**Still open.** The communication step still leaves the GPU idle for about
145 µs, in one of every 5 steps with these settings (phase 27 defers it too). With `nsttcouple` and
`nstpcouple` set to 100 in the `.mdp` file, globals are communicated every
100 steps and nearly all of it goes away (the 1.19× above was measured that
way, before this change).

## Phase 25 details

**Goal.** Until now the longest GPU runs compared with the CPU were 4 ps.
This phase checks that whole simulations stay right over nanoseconds: that
energy is conserved without thermostat or barostat, and that the averages
under NPT match the CPU path.

**How.** `scripts/long-runs.sh` builds two systems from files in the GROMACS
tree:

- **water**: 12,165 atoms of SPC/E water (OPLS-AA), in a 5 nm box;
- **lyso**: lysozyme with AMBER99SB-ILDN in TIP3P water, neutralized with
  Cl⁻, in a dodecahedron: 4,682 atoms.

For each one it minimizes, equilibrates for 100 ps under NPT on the GPU, and
then starts every production run from that same state:

- 1 ns of NVE, and 1 ns of NPT (V-rescale, τ_T = 0.1 ps; C-rescale,
  τ_p = 2 ps), each run once with everything on the GPU and once with
  everything on the CPU, in the same binary;
- 10 ns of NPT on the GPU only.

All runs use 2 fs steps, h-bond constraints, PME with 1.0 nm cut-offs,
dispersion correction and the default pair-list buffer
(`verlet-buffer-tolerance = 0.005`). The GPU and CPU runs are not expected to
follow the same trajectory (MD is chaotic and the arithmetic differs), only
to give the same statistics. "Error" below is `gmx energy`'s block-averaging
estimate.

**NPT, 1 ns** (with the 10 ns GPU run):

| water | GPU | CPU | (GPU − CPU) / error | GPU, 10 ns |
|---|---|---|---|---|
| T (K) | 300.087 ± 0.061 | 300.008 ± 0.057 | +0.95 | 300.013 ± 0.014 |
| P (bar) | 2.3 ± 6.8 | 0.3 ± 9.6 | +0.18 | 4.5 ± 1.7 |
| Density (kg/m³) | 998.07 ± 0.26 | 998.06 ± 0.44 | +0.02 | 998.14 ± 0.09 |
| Potential (kJ/mol) | −189,444 ± 11 | −189,445 ± 19 | +0.05 | −189,450 ± 6 |

| lyso | GPU | CPU | (GPU − CPU) / error | GPU, 10 ns |
|---|---|---|---|---|
| T (K) | 299.953 ± 0.056 | 300.031 ± 0.14 | −0.52 | 299.995 ± 0.021 |
| P (bar) | −9 ± 13 | −12 ± 9 | +0.16 | 1.1 ± 2.9 |
| Density (kg/m³) | 996.70 ± 0.60 | 995.72 ± 0.69 | +1.07 | 997.03 ± 0.20 |
| Potential (kJ/mol) | −62,583.9 ± 2.7 | −62,556.6 ± 12 | −2.22 | −62,574.9 ± 3.6 |

Nine of the ten differences are within about one combined error. The
lysozyme potential energy differs by 27 kJ/mol (0.04%, 2.2 errors); the 10 ns
GPU average lies between the two 1 ns averages, 18 kJ/mol from the CPU's, so
this looks like a short sample rather than a bias. Over the 10 ns the
averages do not drift: water's temperature moves by 0.03 K and its density
by 0.4 kg/m³ from start to end, lysozyme's by 0.13 K and 0.1 kg/m³.

**NVE, 1 ns.** The conserved energy drift from the mdrun log, in kJ/mol/ps
per atom, and the temperature at the start and the end:

| | GPU drift | CPU drift | GPU T | CPU T |
|---|---|---|---|---|
| water | 1.68e-4 | 2.44e-4 | 299.3 → 307.2 K | 299.3 → 309.3 K |
| lyso | 1.28e-4 | 3.60e-4 | 301.2 → 309.9 K | 301.2 → 318.4 K |

Both paths heat up, and the GPU less than the CPU. The drift is within the
budget the default buffer allows (`verlet-buffer-tolerance` is an energy
error of 0.005 kJ/mol/ps per atom), and it comes from the buffer, not from
the GPU code: 200 ps of NVE water from the same state gives

| `verlet-buffer-tolerance` | rlist | GPU drift | CPU drift |
|---|---|---|---|
| 0.005 (default) | 1.000 nm | 1.02e-4 | 2.36e-4 |
| 0.0005 | 1.035 nm | 4.85e-5 | 5.44e-5 |

With the tighter buffer the two paths drift the same, and the GPU loses 3% of
its speed. For NVE runs where the energy should stay put, set
`verlet-buffer-tolerance` lower (or set `rlist` larger), as on any GROMACS
build; with a thermostat the default is fine.

**Speed** in these runs (6 OpenMP threads; the CPU runs shared the cores with
another job, so the CPU numbers are low): water 526 ns/day on the GPU against
108 on the CPU, lysozyme 602 against 164.

**Tested.** `scripts/long-runs.sh` with `--ns 1 --long-ns 10` (about 2 hours
10 minutes on the M4 Pro), and with `--ns 0.01` as a quick check. No code
changed in this phase, so the tests and `validate-metal.sh` are as in
phase 24.

**Still open.** Runs longer than 10 ns, other kinds of system (membranes,
free-energy runs with `-nbfe gpu`), and `-reprod` over long runs.

## Phase 26 details

**Goal.** Run the GROMACS regression tests against the Metal build. They are
the separate `regressiontests-2026.4` package (16.6 MB from
ftp.gromacs.org, MD5 `7098c9e5…`, the sum `cmake/gmxVersionInfo.cmake`
records). Each test runs grompp and mdrun on an input of its own and compares
energies, forces and the final state with reference values. This build uses
`complex/` (42 tests) and `essentialdynamics/` (7), the two sets GROMACS's own
`REGRESSIONTEST_PATH` runs.

`gmxtest.pl` runs each test with mdrun's own choices. When the log shows a
task on the GPU (non-bonded, PME or update), it runs the test again with that
task on the CPU and checks that run too. So one pass checks both paths, and
its count of tests is more than 42.

**Passes.** `scripts/regressiontests.sh` runs five:

| Pass | mdrun options | Result | Tests on the GPU |
|---|---|---|---|
| default | mdrun's choices | 113 of 113 `complex`, 7 of 7 `essentialdynamics` | 36 of 42; 7 of 7 |
| reprod | `-nb gpu -reprod` | 71 of 71 | 36 |
| ranks4 | `-nt 4 -npme 1` | 99 of 99 | 36 |
| fep | `-nbfe gpu` on the free-energy tests | 3 of 3 | 2 |
| fep-reprod | `-nb gpu -nbfe gpu -reprod` on them | 3 of 3 | 2 |

The whole run takes about a minute on the M4 Pro.

**What runs where.** In the default pass 36 tests run non-bonded on the GPU,
17 PME and 26 the update. Six tests are marked `no-nb-gpu-support` by
GROMACS and run on the CPU: `acetonitrilRF`, `argon`, `cbt`, `dec+water`,
`nbnxn-energy-groups` and `reb`. The reprod pass leaves them out, since
`gmxtest.pl` gives them `-nb cpu` and that would clash with `-nb gpu`. Every
task that stays on the CPU in a GPU test does so for a reason that holds for
every GPU backend:
- PME: LJ-PME (`nbnxn-ljpme-*`), `pme-order` 5 and 6, and several ranks
  with no separate PME rank (`dd121`, `nbnxn_vsite`);
- update: virtual sites (`tip4p`, `tip4pflex`, `nbnxn_vsite`, `sw`), shells
  (`sw`), Nose-Hoover (`nbnxn-ljpme-LB*`), `md-vv`, constraint pulling,
  orientation restraints, and domain decomposition with constraints that
  cross update groups (`dd121`).

`-reprod` alone keeps non-bonded on the CPU, since the order-independent
Metal kernels are used only when `-nb gpu` asks for them (phase 10). That is
why the reprod pass passes `-nb gpu`.

**The one failure, and the fix.** With `-nbfe gpu`, `nbnxn-free-energy` and
`nbnxn-free-energy-vv` stopped at setup: "Changing lambda during the run is
not supported with the Metal GPU backend". Both use `delta-lambda = 0.05`.
Phase 7 added that refusal because λ goes to the GPU once, at setup.

The free-energy launch reads λ from the host-side `NBParamGpu` at each
launch, so no copy is needed, only the right value. Patch `0028` adds
`gpu_set_fep_lambda()`, which `do_force` calls before the local free-energy
launch with the current step's λ. Both launches of a step, local and
non-local, then use it. This also covers λ that changes through AWH or
replica exchange, which the refusal did not catch. The refusal is gone.

The code is backend-neutral. CUDA had the same problem, since it reads the
same parameters, but this build can't test CUDA.

**Tested.**
- All five passes, as in the table.
- The fix is what makes the free-energy tests pass. With the
  `gpu_set_fep_lambda()` body emptied, both passes fail, 3 of 3.
- The 104 GROMACS test binaries pass.
- `validate-metal.sh` passes in full (14 cases identical).
- Patches 0001–0028 recreate the submodule exactly.

**Still open.** The tests of an MPI build, and the `extra/` and `tools/` sets,
which GROMACS's own regression test target doesn't run either.

## Phase 27 details

**Goal.** Phase 24 left one gap: the global communication step itself. With
update on the GPU, `τ_T = 0.1 ps` and `τ_p = 2 ps`, mdrun communicates
globals every 5 steps. On that step it waited for the velocities and ran
`compute_globals` between steps, so the GPU sat idle before the next step's
force work, about 145 µs each time.

**Why it can move.** On a plain communication step (no energies, no virial,
no centre-of-mass removal, no pressure coupling, no replica exchange, not the
last step, no search on the next step), `compute_globals` does two things:
- It sums the kinetic energy and pressure. The first reader of these is the
  next step's `update_tcouple()`, which runs after `do_force()`.
- It reduces the stop, checkpoint and reset signals. These are raised in the
  middle of a step (`setSignal()`), and a handler acts only on a signal that
  a reduction has already set.

So if no signal is raised on that step, the reduction finds nothing to
reduce. Running the call just after the next step's `do_force()` then changes
nothing that is read in between. If a signal is raised, the step runs as
before, and signals take effect at the same step as before.

**Change.** Patch `0029`, in `md.cpp`:
- Extends phase 24's deferral to the communication step under those
  conditions.
- Keeps the flags of the deferred call, `CGLO_GSTAT` included, so it is the
  same call, one step later.

**Where to wait.** The deferral can also move the wait for the velocities
into the next step, where the copy overlaps that step's force work. For
small systems, that wait then queues behind the force work. Benchmarked in
12 alternating pairs, with a busy machine:

| Variant | lysozyme, 4.7k atoms | water, 12k atoms |
|---|---|---|
| wait in the next step | 0.966× (faster in 3 of 12) | 1.061× (11 of 12) |
| wait at the end of the step, defer only the sum | 1.007× (10 of 12) | 1.015× (10 of 12) |

A lysozyme trace shows why. The late commits before PME spread fall from
720 to 146 as intended, yet the span per step stays at 295 µs: the idle time
moves to GPU-side gaps before other kernels. At this size the host and the
GPU mostly wait on each other; host waits take 44% of the span.

So the wait moves to the next step only from 10,000 home atoms up.
`GMX_METAL_GSTAT_LATE_WAIT=1` or `0` overrides that choice, and
`GMX_METAL_NO_DEFERRED_GSTAT=1` turns off the whole phase 27 deferral. The
threshold was tuned on this M4 Pro only. A GPU that is faster relative to
its CPU would move it up, and a slower one down.

**Speed.** Same binary, deferral on against `GMX_METAL_NO_DEFERRED_GSTAT=1`,
10 alternating pairs of 10,000 steps (`-resethway -notunepme`, 6 threads,
update on the GPU):

| System | On (ns/day) | Off (ns/day) | Median ratio | On faster |
|---|---|---|---|---|
| lysozyme, 4.7k atoms | 594.7 | 590.4 | 1.007 | 6 of 10 |
| water, 12k atoms | 545.6 | 503.4 | 1.085 | 10 of 10 |
| water, 34k atoms | 252.4 | 242.1 | 1.047 | 10 of 10 |

**Tested.**
- Under `-reprod`, deferral on and off give bit-identical final coordinates
  and energy files, with the wait forced to either place
  (`GMX_METAL_GSTAT_LATE_WAIT=1` and `0`). The runs: water for 1000 steps;
  water for 1003 steps, so the last step is not a communication step;
  lysozyme for 1000 steps; and water with `-resetstep 503`, which raises a
  reset signal. In the last one, both modes reset at step 503.
- A 502-step run that writes a checkpoint, then its continuation to step
  1000: the checkpoints match, and so do the continuation's coordinates and
  energies.
- The 104 GROMACS test binaries pass, `validate-metal.sh` passes in full,
  and `scripts/regressiontests.sh` passes all six passes.
- Patches 0001–0029 recreate the submodule exactly.

**Still open.** A communication step with energies or pressure coupling
still waits between steps. With `nstcalcenergy = 100` and `nstpcouple = 25`,
that is 1 step in 25.
