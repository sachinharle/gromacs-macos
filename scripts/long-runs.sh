#!/usr/bin/env bash
# Long-run stability of the Metal GPU path against the CPU path, in one build.
#
#   scripts/long-runs.sh [--gmx PATH] [--workdir DIR] [--ns N] [--long-ns N]
#                        [--systems "water lyso"] [--ntomp N]
#
# For each system (a 12k-atom SPC/E water box; lysozyme in TIP3P water with
# counter-ions, AMBER99SB-ILDN), all built from files in the GROMACS tree:
#
# 1. energy minimization, then 100 ps of NPT equilibration (on the GPU);
# 2. from that same state, N ns of NVE and N ns of NPT, once with everything on
#    the GPU (-nb -pme -update gpu, and -bonded gpu for lysozyme) and once with
#    everything on the CPU;
# 3. optionally a longer NPT run on the GPU only (--long-ns; 0 skips it).
#
# It then compares, for each pair, the NVE drift of the conserved energy and
# the NPT averages (temperature, pressure, density, volume, potential energy)
# with their error estimates, and writes the tables to DIR/summary.txt. The
# GPU and CPU runs are not expected to follow the same trajectory (they are
# chaotic and the arithmetic differs), only the same statistics.
#
# Defaults: install-metal/bin/gmx, ./long-runs, --ns 1, --long-ns 10,
# --ntomp 6. All production runs use 2 fs steps, h-bond constraints, PME with
# 1.0 nm cut-offs and the default pair-list buffer.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GMX="$ROOT/install-metal/bin/gmx"
WORK="$PWD/long-runs"
NS=1 LONG_NS=10 SYSTEMS="water lyso" NTOMP=6

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gmx) GMX="$2"; shift 2 ;;
    --workdir) WORK="$2"; shift 2 ;;
    --ns) NS="$2"; shift 2 ;;
    --long-ns) LONG_NS="$2"; shift 2 ;;
    --systems) SYSTEMS="$2"; shift 2 ;;
    --ntomp) NTOMP="$2"; shift 2 ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
abspath() { (cd "$(dirname "$1")" && echo "$PWD/$(basename "$1")"); }
GMX="$(abspath "$GMX")"
[[ -x "$GMX" ]] || { echo "no gmx at $GMX (build with scripts/build.sh --metal, or pass --gmx)" >&2; exit 1; }
PDB="$ROOT/gromacs/src/testutils/simulationdatabase/lysozyme.pdb"
mkdir -p "$WORK"; WORK="$(cd "$WORK" && pwd)"
export GMX_MAXBACKUP=-1
steps() { python3 -c "print(round($1 * 500000))"; }   # ns -> 2 fs steps

run() { # log command...
  local log="$1"; shift
  "$@" > "$log" 2>&1 || { echo "FAILED: $*  (see $log)" >&2; tail -15 "$log" >&2; exit 1; }
}
G() { "$GMX" "$@" -quiet; }
# Pure water has no bonded interactions, and mdrun refuses -bonded gpu then.
gpu_flags() { echo "-nb gpu -pme gpu -update gpu$([[ $1 != water ]] && echo ' -bonded gpu')"; }
CPU=(-nb cpu -pme cpu -update cpu -bonded cpu)

common_mdp() {
  cat <<MDP
integrator = md
dt = 0.002
cutoff-scheme = Verlet
coulombtype = PME
rcoulomb = 1.0
rvdw = 1.0
DispCorr = EnerPres
constraints = h-bonds
nstcalcenergy = 100
nstenergy = 500
nstlog = 5000
nstxout-compressed = 0
MDP
}
coupling_mdp() { # tc-grps
  local t="" r="" g; for g in $1; do t+="0.1 "; r+="300 "; done
  cat <<MDP
tc-grps = $1
tcoupl = V-rescale
tau-t = $t
ref-t = $r
pcoupl = C-rescale
tau-p = 2.0
ref-p = 1.0
compressibility = 4.5e-5
MDP
}

prepare() { # system
  local s="$1" d="$WORK/$1"
  mkdir -p "$d"; cd "$d"
  [[ -f equil.cpt ]] && return 0
  echo "== $s: build, minimize, equilibrate ($(date +%H:%M))"
  printf 'integrator = steep\nnsteps = 5000\nemtol = 500\ncutoff-scheme = Verlet\ncoulombtype = PME\nrcoulomb = 1.0\nrvdw = 1.0\n' > em.mdp
  if [[ $s == water ]]; then
    run solvate.log G solvate -cs spc216 -box 5 5 5 -o conf.gro
    local n; n=$(( ($(sed -n 2p conf.gro)) / 3 ))
    printf '#include "oplsaa.ff/forcefield.itp"\n#include "oplsaa.ff/spce.itp"\n[ system ]\nwater\n[ molecules ]\nSOL %s\n' "$n" > topol.top
    TC="System"
  else
    run pdb2gmx.log G pdb2gmx -f "$PDB" -o prot.gro -p topol.top -ff amber99sb-ildn -water tip3p -ignh
    run editconf.log G editconf -f prot.gro -o box.gro -d 1.0 -bt dodecahedron
    run solvate.log G solvate -cp box.gro -cs spc216 -o solv.gro -p topol.top
    run ions-grompp.log G grompp -f em.mdp -c solv.gro -p topol.top -o ions.tpr -maxwarn 1
    echo SOL | run genion.log G genion -s ions.tpr -o conf.gro -p topol.top -pname NA -nname CL -neutral
    TC="Protein Non-Protein"
  fi
  run em-grompp.log G grompp -f em.mdp -c conf.gro -p topol.top -o em.tpr
  run em.out G mdrun -s em.tpr -deffnm em -ntmpi 1 -ntomp "$NTOMP" -pin off -nb gpu
  { common_mdp; coupling_mdp "$TC"; printf 'nsteps = 50000\ngen-vel = yes\ngen-temp = 300\ngen-seed = 1\n'; } > equil.mdp
  run equil-grompp.log G grompp -f equil.mdp -c em.gro -p topol.top -o equil.tpr
  run equil.out G mdrun -s equil.tpr -deffnm equil -ntmpi 1 -ntomp "$NTOMP" -pin off $(gpu_flags "$s")
  { common_mdp; printf 'tcoupl = no\npcoupl = no\ncontinuation = yes\n'; } > nve.mdp
  { common_mdp; coupling_mdp "$TC"; printf 'continuation = yes\n'; } > npt.mdp
}

production() { # system kind device ns
  local s="$1" kind="$2" dev="$3" ns="$4" d="$WORK/$1" name="$2-$3"
  [[ "$ns" == 0 ]] && return 0
  [[ $kind == npt-long ]] && name="npt-long-$dev"
  cd "$d"
  [[ -f "$name.edr" && -f "$name.done" ]] && return 0
  local mdp=nve.mdp; [[ $kind != nve ]] && mdp=npt.mdp
  { cat "$mdp"; echo "nsteps = $(steps "$ns")"; } > "$name.mdp"
  run "$name-grompp.log" G grompp -f "$name.mdp" -c equil.gro -t equil.cpt -p topol.top -o "$name.tpr"
  local flags; read -r -a flags <<< "$(gpu_flags "$s")"; [[ $dev == cpu ]] && flags=("${CPU[@]}")
  echo "== $s: $kind on the $dev, $ns ns ($(date +%H:%M))"
  run "$name.out" G mdrun -s "$name.tpr" -deffnm "$name" -ntmpi 1 -ntomp "$NTOMP" -pin off -noconfout "${flags[@]}"
  echo "   $(awk '/^Performance:/ { print $2 " ns/day" }' "$name.log")"
  touch "$name.done"
}

for s in $SYSTEMS; do
  prepare "$s"
  for kind in nve npt; do for dev in gpu cpu; do production "$s" "$kind" "$dev" "$NS"; done; done
  production "$s" npt-long gpu "$LONG_NS"
done

# --- analysis ------------------------------------------------------------------
cd "$WORK"
for s in $SYSTEMS; do
  for f in "$s"/*.edr; do
    [[ -f "${f%.edr}.done" ]] || continue
    printf 'Conserved-En.\nTotal-Energy\nTemperature\nPressure\nDensity\nVolume\nPotential\n\n' \
      | "$GMX" energy -f "$f" -o "${f%.edr}-energy.xvg" > "${f%.edr}-energy.txt" 2>&1 || true
  done
done
python3 - "$WORK" $SYSTEMS <<'PY' | tee "$WORK/summary.txt"
import math, os, re, sys
work, systems = sys.argv[1], sys.argv[2:]
num = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|--"
row = re.compile(rf"^(\S.*?)\s+({num})\s+({num})\s+({num})\s+({num})\s+\((.*)\)\s*$")
def energy(path):
    out = {}
    try:
        lines = open(path).read().splitlines()
    except OSError:
        return out
    for l in lines:
        m = row.match(l)
        if m:
            v = [None if x == "--" else float(x) for x in m.groups()[1:5]]
            out[m.group(1).strip()] = dict(avg=v[0], err=v[1], rmsd=v[2], drift=v[3], unit=m.group(6))
    return out
def logval(path, pat):
    try:
        m = re.search(pat, open(path).read())
        return float(m.group(1)) if m else None
    except OSError:
        return None
def f(x, spec):
    return "–" if x is None else format(x, spec)
def pm(e):
    return f"{f(e['avg'], '.6g')} ± {f(e['err'], '.2g')}"
def natoms(s):
    with open(os.path.join(work, s, "equil.gro")) as f:
        f.readline(); return int(f.readline())
for s in systems:
    d = os.path.join(work, s); n = natoms(s)
    print(f"\n## {s} ({n} atoms)\n")
    rows = []
    for dev in ("gpu", "cpu"):
        e = energy(os.path.join(d, f"nve-{dev}-energy.txt"))
        logd = logval(os.path.join(d, f"nve-{dev}.log"), r"Conserved energy drift: ([-+0-9.eE]+) kJ/mol/ps per atom")
        if "Conserved En." in e or logd is not None:
            tot = e.get("Conserved En.") or e.get("Total Energy") or {}
            rows.append((dev, logd, tot.get("rmsd"), tot.get("drift"), e.get("Temperature", {}).get("avg")))
    if rows:
        print("NVE | energy drift (kJ/mol/ps per atom, mdrun log) | total-energy RMSD (kJ/mol) | total-energy drift over the run (kJ/mol) | T (K)")
        print("---|---|---|---|---")
        for dev, dr, rmsd, tot, t in rows:
            print(f"{dev.upper()} | {f(dr, '.2e')} | {f(rmsd, '.3g')} | {f(tot, '.3g')} | {f(t, '.2f')}")
        print()
    g = energy(os.path.join(d, "npt-gpu-energy.txt")); c = energy(os.path.join(d, "npt-cpu-energy.txt"))
    L = energy(os.path.join(d, "npt-long-gpu-energy.txt"))
    if g and c:
        print("NPT | GPU avg ± err | CPU avg ± err | difference / combined err" + (" | long GPU avg ± err (drift over run)" if L else ""))
        print("---|---|---|---" + ("|---" if L else ""))
        for k in ("Temperature", "Pressure", "Density", "Volume", "Potential"):
            if k not in g or k not in c: continue
            a, b = g[k], c[k]
            ce = math.hypot(a["err"] or 0, b["err"] or 0)
            z = (a["avg"] - b["avg"]) / ce if ce else None
            line = f"{k} ({a['unit']}) | {pm(a)} | {pm(b)} | {f(z, '+.2f')}"
            if L and k in L:
                line += f" | {pm(L[k])} ({f(L[k]['drift'], '+.3g')})"
            print(line)
PY
