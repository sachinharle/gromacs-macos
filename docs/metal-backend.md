# Metal backend: design and roadmap

GROMACS offloads work to GPUs through CUDA, HIP, SYCL and OpenCL. None of
these is a good fit for Apple GPUs: Apple has deprecated OpenCL, and there is
no CUDA, HIP or mainstream SYCL implementation for Metal. This project adds
a **Metal** backend so `mdrun` can use the GPU in Apple Silicon Macs.

## Facts that shape the design

- **Unified memory.** CPU and GPU share physical memory. `MTLStorageModeShared`
  buffers could make host↔device copies unnecessary, with the CPU writing
  coordinates and reading forces in place. Phase 2 still performs real
  copies, keeping GROMACS' stream-ordered semantics; dropping them is a later
  optimisation.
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
| 4 | GPU update and constraints (LINCS/SETTLE), bonded interactions, GPU-resident steps | `patches/` | planned |

Each phase is validated against the CPU SIMD path in the same build.
From phase 2 on, `scripts/validate-metal.sh` does this inside `mdrun`.
In phase 3, these GROMACS unit tests pass in a clean Metal build:
`ewald-test`, `fft-test`, `nbnxm-test` and `gpu_utils-test`. The PME and
FFT tests run on the GPU. The rest of the unit tests and the regression
tests have not been run against the Metal build yet.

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
- Update, constraints and bonded interactions are still on the CPU; that is
  phase 4.

Fixed along the way, in GROMACS itself (patch 0006): when an error was
thrown after the GPU streams existed, such as a kernel compile failure,
`mdrun` crashed while unwinding instead of printing the error. The stream
manager is now destroyed after the tasks that use it, as on the normal exit
path.
