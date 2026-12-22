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

## Current series: the Metal GPU backend (phase 2)

| Patch | Contents |
|---|---|
| `0001` | `GMX_GPU=Metal` in CMake, `GMX_GPU_METAL` define, `cmake/gmxManageMetal.cmake` |
| `0002` | Metal `DeviceContext`, `DeviceStream`, `DeviceBuffer`, `GpuEventSynchronizer`, region timer and device detection (`gpu_utils/`, `hardware/`) |
| `0003` | `nbnxm/metal/`: MSL non-bonded and pruning kernels and their host code |
| `0004` | Keeps PME, bonded and update on the CPU in Metal builds (stubs and capability flags) |

The series applies to a clean v2026.4 checkout with `git am` and leaves no
diff against the tree it was exported from. See `docs/metal-backend.md`.
