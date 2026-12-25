#!/usr/bin/env python3
"""Summarize and compare GMX_METAL_TRACE command-buffer traces.

Run mdrun with GMX_METAL_TRACE=FILE to write a trace at exit: one line per
command buffer (queue, label, when the CPU committed it, when the GPU started
and finished it) and one per host wait (queue 0: when the host began waiting,
when the GPU work it waited for ended, when the host resumed). Times are in
microseconds.

  scripts/metal-trace.py summary TRACE [--skip F] [--steps N] [--top N]
  scripts/metal-trace.py compare BEFORE AFTER [--skip F] [--steps N] [--top N]

summary prints, per label, how many command buffers ran and their GPU time;
how much of the span the GPU was busy; the idle time before each label,
split into GPU-side gaps (committed before the GPU got to it) and late
commits (the GPU was idle waiting for the CPU to commit it); and the host
waits. compare prints the per-step GPU time and count of each label in two
traces side by side.

Labels lose their byte counts ("copy H2D pinned 437760" counts as "copy H2D
pinned"). A command buffer that holds several operations (phase 18 batching)
keeps its combined label, with repeats counted: "clear×3+copy H2D pinned".
Command buffers can overlap on the GPU, so the GPU times of the labels add up
to more than the busy time; "share" is each label's part of their sum. Per-step numbers
divide by the number of non-bonded kernel launches unless --steps is given.
The first 10% of command buffers are skipped as warm-up (--skip).

Only the Python standard library is used.
"""

import argparse
import csv
import re
import statistics
import sys
from collections import defaultdict


def compact(label):
    """Strip byte counts and write runs of the same operation as name×n."""
    parts = re.sub(r" \d+", "", label).split("+")
    out = []
    for p in parts:
        if out and out[-1][0] == p:
            out[-1][1] += 1
        else:
            out.append([p, 1])
    return "+".join(p if n == 1 else f"{p}×{n}" for p, n in out)


class Trace:
    def __init__(self, path, skip):
        self.path = path
        rows = []
        waits = []
        try:
            f = open(path, newline="")
        except OSError as e:
            sys.exit(f"{path}: {e.strerror}")
        with f:
            reader = csv.DictReader(f, delimiter="\t")
            if not reader.fieldnames or "gpu_start_us" not in reader.fieldnames:
                sys.exit(f"{path}: not a GMX_METAL_TRACE file")
            for r in reader:
                rec = (
                    float(r["commit_us"]),
                    float(r["gpu_start_us"]),
                    float(r["gpu_end_us"]),
                    compact(r["label"]),
                )
                (waits if r["queue"] == "0" else rows).append(rec)
        if not rows:
            sys.exit(f"{path}: no command buffers in the trace")
        rows.sort()  # by commit time
        first = rows[int(len(rows) * skip)][0] if skip > 0 else rows[0][0]
        self.rows = [r for r in rows if r[0] >= first and r[1] > 0]
        self.waits = [w for w in waits if w[0] >= first]

    def steps(self, override):
        if override:
            return override
        n = sum(1 for r in self.rows if "nbnxm_kernel" in r[3])
        return n or None

    def per_label(self):
        d = defaultdict(list)
        for _, start, end, label in self.rows:
            d[label].append(end - start)
        return d

    def busy(self):
        """GPU busy time (union of command-buffer intervals) and span, in us."""
        iv = sorted((r[1], r[2]) for r in self.rows)
        busy = 0.0
        cs, ce = iv[0]
        for s, e in iv[1:]:
            if s > ce:
                busy += ce - cs
                cs, ce = s, e
            else:
                ce = max(ce, e)
        busy += ce - cs
        return busy, max(e for _, e in iv) - iv[0][0]

    def idle_before(self):
        """Idle time before each label: [gpu-side n, us, late-commit n, us after commit]."""
        d = defaultdict(lambda: [0, 0.0, 0, 0.0])
        order = sorted(self.rows, key=lambda r: r[1])
        end = order[0][2]
        for commit, start, stop, label in order[1:]:
            gap = start - end
            if gap > 0:
                if commit <= end:
                    d[label][0] += 1
                    d[label][1] += gap
                else:
                    d[label][2] += 1
                    d[label][3] += min(gap, start - commit)
            end = max(end, stop)
        return d


def fmt_us(us):
    return f"{us / 1000:9.1f} ms" if us >= 10000 else f"{us:9.1f} us"


def summary(args):
    t = Trace(args.trace, args.skip)
    steps = t.steps(args.steps)
    busy, span = t.busy()
    print(f"{t.path}")
    print(f"  command buffers {len(t.rows)}", end="")
    if steps:
        print(f", steps {steps}, {len(t.rows) / steps:.2f} per step", end="")
    print()
    print(f"  span {fmt_us(span).strip()}, GPU busy {fmt_us(busy).strip()}, idle {100 * (1 - busy / span):.1f}%")
    if steps:
        print(f"  per step: span {span / steps:.1f} us, busy {busy / steps:.1f} us")

    print("\n  GPU time by label")
    print(f"    {'label':48s} {'count':>7s} {'total':>12s} {'mean us':>9s} {'median':>9s} {'share':>7s}")
    labels = t.per_label()
    total = sum(sum(v) for v in labels.values())
    for label, v in sorted(labels.items(), key=lambda x: -sum(x[1]))[: args.top]:
        print(
            f"    {label[:48]:48s} {len(v):7d} {fmt_us(sum(v))} {statistics.mean(v):9.1f}"
            f" {statistics.median(v):9.1f} {100 * sum(v) / total:6.1f}%"
        )

    idle = t.idle_before()
    print("\n  GPU idle before label (gpu-side: committed in time; late: GPU waited for the commit)")
    print(f"    {'label':48s} {'gpu-side':>9s} {'total':>12s} {'late':>7s} {'after commit':>13s}")
    for label, (n1, s1, n2, s2) in sorted(idle.items(), key=lambda x: -(x[1][1] + x[1][3]))[: args.top]:
        print(f"    {label[:48]:48s} {n1:9d} {fmt_us(s1)} {n2:7d} {fmt_us(s2):>13s}")

    if t.waits:
        print("\n  host waits (wait: from start of the wait to resume; late wake: from GPU end to resume)")
        print(f"    {'kind':12s} {'count':>7s} {'wait total':>12s} {'late wake mean':>15s}")
        w = defaultdict(lambda: [0, 0.0, []])
        for began, gpu_end, woke, label in t.waits:
            w[label][0] += 1
            w[label][1] += woke - began
            if gpu_end > began:
                w[label][2].append(woke - gpu_end)
        for label, (n, total, late) in sorted(w.items(), key=lambda x: -x[1][1]):
            mean = f"{statistics.mean(late):12.1f} us" if late else f"{'-':>15s}"
            print(f"    {label:12s} {n:7d} {fmt_us(total)} {mean}")


def compare(args):
    a, b = Trace(args.before, args.skip), Trace(args.after, args.skip)
    sa, sb = a.steps(args.steps), b.steps(args.steps)
    if not sa or not sb:
        sys.exit("no non-bonded kernel launches to count steps by: pass --steps")
    la, lb = a.per_label(), b.per_label()
    (busy_a, span_a), (busy_b, span_b) = a.busy(), b.busy()
    print(f"before: {a.path} ({sa} steps)\nafter:  {b.path} ({sb} steps)\nper step:\n")
    print(f"  {'':48s} {'before':>10s} {'after':>10s} {'ratio':>7s}")

    def row(name, x, y, unit="us"):
        ratio = f"{y / x:6.2f}x" if x else "      -"
        print(f"  {name[:48]:48s} {x:8.1f}{unit:>2s} {y:8.1f}{unit:>2s} {ratio}")

    row("span", span_a / sa, span_b / sb)
    row("GPU busy", busy_a / sa, busy_b / sb)
    row("GPU idle", (span_a - busy_a) / sa, (span_b - busy_b) / sb)
    row("command buffers", len(a.rows) / sa, len(b.rows) / sb, "")
    print(f"\n  GPU time by label, us per step (count per step)")
    keys = sorted(set(la) | set(lb), key=lambda k: -(sum(la.get(k, [])) / sa + sum(lb.get(k, [])) / sb))
    for k in keys[: args.top]:
        x, y = sum(la.get(k, [])) / sa, sum(lb.get(k, [])) / sb
        cx, cy = len(la.get(k, [])) / sa, len(lb.get(k, [])) / sb
        ratio = f"{y / x:6.2f}x" if x else "      -"
        print(f"  {k[:48]:48s} {x:8.1f} ({cx:4.1f}) {y:8.1f} ({cy:4.1f}) {ratio}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("summary", "compare"):
        s = sub.add_parser(name)
        if name == "summary":
            s.add_argument("trace")
        else:
            s.add_argument("before")
            s.add_argument("after")
        s.add_argument("--skip", type=float, default=0.1, help="fraction of command buffers to skip as warm-up (0.1)")
        s.add_argument("--steps", type=int, help="number of steps in the trace after --skip (default: non-bonded launches)")
        s.add_argument("--top", type=int, default=15, help="labels to show (15)")
    args = p.parse_args()
    (summary if args.cmd == "summary" else compare)(args)


if __name__ == "__main__":
    main()
