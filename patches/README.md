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

## Current series: the Metal GPU backend (phase 3)

| Patch | Contents |
|---|---|
| `0001` | `GMX_GPU=Metal` in CMake, `GMX_GPU_METAL` define, `cmake/gmxManageMetal.cmake` |
| `0002` | Metal `DeviceContext`, `DeviceStream`, `DeviceBuffer`, `GpuEventSynchronizer`, region timer, kernel launch helpers and device detection (`gpu_utils/`, `hardware/`) |
| `0003` | `nbnxm/metal/`: MSL non-bonded and pruning kernels and their host code |
| `0004` | `fft/`: the built-in Metal GPU FFT (`FftBackend::Metal`) |
| `0005` | `ewald/`: MSL PME spline/spread, solve and gather kernels; capability flags (bonded and update stay on the CPU) |
| `0006` | `mdrun`: destroy GPU streams after the tasks that use them when an exception unwinds `mdrunner()` (not Metal-specific) |

The series applies to a clean v2026.4 checkout with `git am` and leaves no
diff against the tree it was exported from. See `docs/metal-backend.md`.
