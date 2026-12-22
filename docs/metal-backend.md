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
| 1 | Port the NBNXM cluster-pair kernel (from `src/gromacs/nbnxm/opencl/nbnxm_ocl_kernel.clh`) to MSL, Ewald and LJ-PME variants, exclusion masks, pruning kernel | `metal/` | next |
| 2 | `GMX_GPU=Metal` in CMake; `DeviceContext`, `DeviceStream`, `DeviceBuffer`, `GpuEventSynchronizer` implementations in `src/gromacs/gpu_utils/`; hook the kernels into `nbnxm/metal/` | `patches/` | planned |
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
