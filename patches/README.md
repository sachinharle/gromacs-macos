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

The series is empty for now. The first patches will add `GMX_GPU=Metal` to the
GROMACS CMake system and hook `metal/` in as an NBNXM backend
(see `docs/metal-backend.md`).
