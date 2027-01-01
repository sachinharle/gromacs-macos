# Patch series against upstream GROMACS

This directory holds the changes this project makes to GROMACS, as a numbered
`git format-patch` series applied on top of the release pinned by the
`gromacs/` submodule (currently **v2026.4**).

Workflow:

```bash
scripts/apply-patches.sh          # apply the series onto gromacs/
cd gromacs && git commit ...      # make changes as normal commits
scripts/export-patches.sh         # write them back here
```

To move to a new GROMACS release: check out the new tag in `gromacs/`,
run `scripts/apply-patches.sh`, resolve conflicts, then export again.

## Current series: the Metal GPU backend (phase 27)

| Patch | Contents |
|---|---|
| `0001` | `GMX_GPU=Metal` in CMake, `GMX_GPU_METAL` define, `cmake/gmxManageMetal.cmake` |
| `0002` | Metal `DeviceContext`, `DeviceStream`, `DeviceBuffer`, `GpuEventSynchronizer`, region timer, kernel launch helpers and device detection (`gpu_utils/`, `hardware/`) |
| `0003` | `nbnxm/metal/`: MSL non-bonded and pruning kernels and their host code |
| `0004` | `fft/`: the built-in Metal GPU FFT (`FftBackend::Metal`) |
| `0005` | `ewald/`: MSL PME spline/spread, solve and gather kernels; capability flags |
| `0006` | `mdrun`: destroy GPU streams after the tasks that use them when an exception unwinds `mdrunner()` (not Metal-specific) |
| `0007` | `gpu_utils/`: `gmx::metal::KernelLibrary`, a per-source cache of compiled Metal pipelines |
| `0008` | `mdlib/`, `nbnxm/`: leap-frog, LINCS, SETTLE, coordinate scaling and force reduction kernels; the x-to-xq buffer op; `BufferOps` and `Update` capabilities |
| `0009` | `listed_forces/`: the MSL bonded kernel and its launcher; `Bonded` capability |
| `0010` | `gpu_utils/`: one Metal command queue for all streams (`GMX_METAL_MULTI_QUEUE` for one per stream); the `GMX_METAL_TRACE` command-buffer trace; run-time threadgroup memory for dispatches |
| `0011` | `fft/`: paired real lines in the real-to-complex and complex-to-real passes; one specialized pipeline per pass |
| `0012` | `nbnxm/`: MSL free-energy kernels (perturbed pairs and foreign λ) and their launcher; the A/B charge and LJ parameter upload for Metal |
| `0013` | `gpu_utils/`, `taskassignment/`: `NonbondedFE` capability for Metal, so `mdrun -nbfe gpu` works; refuses LJ-PME and `delta-lambda` with Metal |
| `0014` | `fft/`: symmetric radix-11 and radix-13 butterflies with literal coefficients in the Metal FFT |
| `0015` | `nbnxm/`, `mdrun/`, `taskassignment/`: reproducible Metal non-bonded kernels (fixed-point force sums, fixed-order energy and shift-force reductions), so `mdrun -reprod -nb gpu` works |
| `0016` | `ewald/`, `mdrun/`: reproducible Metal PME kernels (fixed-point charge spreading, fixed-order solve energy and virial), so `-reprod` can run PME on the GPU too |
| `0017` | `listed_forces/`, `mdlib/`, `gpu_utils/`: reproducible Metal bonded kernel (fixed-point sums) and update kernels (LINCS corrections summed in a fixed order, per-threadgroup virial slots); one `metal::setReproducible()` switch for all Metal kernels; `metal::ScratchBuffer` |
| `0018` | `nbnxm/metal/`, `mdrun/`: reproducible Metal free-energy kernels (fixed-point forces, per-entry slots summed in a fixed order by `nbnxm_fep_reduce`), so `-nbfe gpu -reprod` is allowed |
| `0019` | `gpu_utils/`: one shared Metal command queue per thread-MPI rank instead of per process, so ranks' GPU work can overlap |
| `0020` | `nbnxm/metal/`: faster `-reprod` non-bonded kernel: fixed-point force atomics spread over lanes, and the two SIMD-groups' i-forces summed before one fixed-point addition |
| `0021` | `gpu_utils/`: pinned host memory (`pmalloc`) wrapped in no-copy Metal buffers, so copies to and from it are direct blits without a staging buffer or CPU copy; `isHostMemoryPinned` for Metal (`GMX_METAL_NO_ZERO_COPY` turns it off) |
| `0022` | `gpu_utils/`: clears and asynchronous copies batched into the next kernel's command buffer; markers on a rank's shared queue record the last command buffer instead of committing an empty one (`GMX_METAL_NO_BATCHING` turns both off) |
| `0023` | `gpu_utils/`: every command buffer signals its own completion event; host waits spin on them before blocking (`GMX_METAL_SPIN_US`, default 5000) |
| `0024` | `gpu_utils/`: waits from another queue wait for each earlier unfinished command buffer's completion event; markers commit no command buffer in multi-queue mode |
| `0025` | `gpu_utils/`: GPU timings off by default on Metal, as with CUDA and SYCL (`GMX_ENABLE_GPU_TIMING` turns them on) |
| `0026` | `gpu_utils/`: failed command buffers count as finished and are reported; host waits stop mdrun with an error after `GMX_METAL_WAIT_TIMEOUT_S` (default 60 s) |
| `0027` | `mdrun/`: with update on a Metal GPU, the step before a global communication step defers its half-step kinetic energy until the next step's GPU work is launched (`GMX_METAL_NO_DEFERRED_EKIN=1` turns it off) |
| `0028` | `nbnxm/`, `mdlib/`, `taskassignment/`: the GPU free-energy kernels get the current λ before each step's launch (`gpu_set_fep_lambda()`), so `-nbfe gpu` works when λ changes during the run; drops the Metal refusal of a non-zero `delta-lambda` |
| `0029` | `mdrun/`: with update on a Metal GPU, a plain global communication step with no signal raised also defers its `compute_globals` to the next step, and from 10,000 atoms up its velocity wait too (`GMX_METAL_NO_DEFERRED_GSTAT=1` turns it off, `GMX_METAL_GSTAT_LATE_WAIT=0/1` picks the wait) |

The series applies to a clean v2026.4 checkout with `git am` and leaves no
diff against the tree it was exported from. See `docs/metal-backend.md`.
