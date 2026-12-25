# GPU CI on your own Mac (self-hosted runner)

GitHub's hosted macOS runners have only a paravirtual GPU, which the Metal
backend rejects, so the `ci` workflow can check the build and the CPU paths
but none of the GPU code. The `gpu` workflow (`.github/workflows/gpu.yml`)
runs the GPU checks on a Mac with an Apple GPU that you register as a
self-hosted runner. GitHub does not bill minutes on self-hosted runners.

Each run (`scripts/ci-gpu.sh`):

1. checks the host: Apple Silicon, a real GPU, the build tools;
2. applies `patches/*.patch` to the pinned GROMACS commit;
3. builds and tests the standalone backend in `metal/`;
4. builds GROMACS with `GMX_GPU=Metal` and runs its whole test suite, now
   with the GPU cases running instead of skipping;
5. runs `scripts/validate-metal.sh` against that build.

A missing GPU fails the job instead of skipping it. Source, build and
validation output stay in `ci-cache/` next to the runner's checkout, and only
files whose content changed are rewritten, so later builds are incremental.

## Run it by hand first

The same script works without a runner:

```bash
scripts/ci-gpu.sh
```

It uses `~/Library/Caches/gromacs-macos-ci` (or `--root DIR`). A cold run
builds everything; a run with no changes only re-runs the tests and the
validation.

## Or post the result to a pull request, without a runner

`scripts/gpu-status.sh` runs the same pass on a pull request's commit and
posts the result to GitHub as a commit status, so the pull request shows a
**metal-gpu (local)** check, the same way it would show a workflow's:

```bash
scripts/gpu-status.sh --pr 24        # the head commit of pull request 24
scripts/gpu-status.sh                # the pull request of the current branch
scripts/gpu-status.sh --commit main  # any pushed commit
```

- It checks out the commit in a scratch worktree and runs that commit's own
  `scripts/ci-gpu.sh`, so it tests exactly what was pushed, whatever is in
  your checkout. Commits from before phase 16 have no `ci-gpu.sh` and are
  refused.
- The check is **pending** while it runs, then **success** or **failure**,
  with the first failure in its description. If the script is interrupted,
  it posts **error**. The full log is in `logs/` in the cache folder.
- It needs `gh` signed in with write access to the repository; nothing has to
  be set up on GitHub. `--dry-run` runs the checks and posts nothing.
- It refuses pull requests from forks, whose code would run on your Mac.
- Unlike a runner, nothing runs by itself: run it after pushing. A new push
  to the pull request has no check until you run it again.

## Set up the runner

You need admin rights on the repository, and on the Mac: Xcode Command Line
Tools and Homebrew.

1. Install the build tools:

   ```bash
   brew install cmake ninja libomp fftw
   ```

2. On GitHub, open the repository's **Settings → Actions → Runners → New
   self-hosted runner**, and pick **macOS** and **ARM64**. The page shows the
   commands to download the runner and configure it with a one-time token. Run
   them in a folder of your choice, for example `~/actions-runner`.

3. When `./config.sh` asks for additional labels, enter `metal-gpu`. The
   workflow asks for `self-hosted`, `macOS`, `ARM64` and `metal-gpu`; the
   first three are added for you. (To add the label later: the runner's page
   on GitHub, or re-run `./config.sh`.)

4. Start it. To try it, `./run.sh` in that folder. To keep it running, install
   it as a service, which starts at login:

   ```bash
   ./svc.sh install
   ./svc.sh start
   ```

   The service is a LaunchAgent: it runs while you are logged in.

5. Turn the workflow on by setting the repository variable
   `METAL_GPU_RUNNER` to `true`, under **Settings → Secrets and variables →
   Actions → Variables**, or with the GitHub CLI:

   ```bash
   gh variable set METAL_GPU_RUNNER --body true
   ```

   Until then the `gpu` job is skipped, so pull requests do not wait for a
   runner that does not exist.

6. Check it: **Actions → gpu → Run workflow**, or push to a pull request
   branch. The job summary shows the validation tables.

To turn off the hosted `ci` job (for example while hosted minutes are
unavailable), set the variable `HOSTED_MACOS_CI` to `false`.

## Things to know

- **What it runs.** The runner runs the workflow's code from this
  repository's branches as your user, with your files. Keep the repository
  private, and only let people you trust push to it. The workflow refuses pull
  requests from forks.
- **Load.** A run builds with one job per performance core and then uses the
  GPU for the tests and the validation. Benchmarks on the same Mac during a run
  are not reliable.
- **Disk.** `ci-cache/` holds a GROMACS source tree, a build with its tests and
  the last validation output.
- **One run at a time.** A runner takes one job at a time, and the script
  refuses to share its folder with another run (by hand, for example). A lock
  left by a run that died is taken over.
- **Logs.** A failed run uploads its build and validation logs as the
  `metal-gpu-logs` artifact, kept for 14 days.
