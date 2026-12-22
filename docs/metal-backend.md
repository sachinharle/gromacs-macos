# Metal backend: design and roadmap

GROMACS offloads work to GPUs through CUDA, HIP, SYCL and OpenCL. None of
these is a good fit for Apple GPUs: Apple has deprecated OpenCL, and there is
no CUDA, HIP or mainstream SYCL implementation for Metal. This project adds
a **Metal** backend so `mdrun` can use the GPU in Apple Silicon Macs.

## Facts that shape the design

- **Unified memory.** CPU and GPU share physical memory. `MTLStorageModeShared`
  buffers mean no host↔device copies: the CPU can write coordinates and read
  forces in place. Much of GROMACS' transfer and staging logic can become
  a no-op.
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
| 2 | `GMX_GPU=Metal` in CMake; `DeviceContext`, `DeviceStream`, `DeviceBuffer`, `GpuEventSynchronizer` implementations in `src/gromacs/gpu_utils/`; hook the kernels into `nbnxm/metal/` | `patches/` | next |
| 3 | PME on the GPU: spread/gather kernels plus VkFFT's Metal backend for the 3D FFT | `patches/` | planned |
| 4 | GPU update and constraints (LINCS/SETTLE), bonded interactions, GPU-resident steps | `patches/` | planned |

Each phase is validated against the CPU SIMD path in the same build, with
GROMACS' own test suite (`ctest -L GTest`) plus the
`gmx nonbonded-benchmark` and regression tests.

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

**Not covered yet:**

- Lorentz-Berthelot combination rule for LJ-PME
- Force-switch and potential-switch LJ modifiers
- Twin-range cutoffs (rvdw < rcoulomb)
- Free-energy perturbation (which GROMACS also runs on the CPU)
- Triclinic boxes (the CPU list builder assumes a rectangular box)
