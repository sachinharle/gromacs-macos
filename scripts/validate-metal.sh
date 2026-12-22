#!/usr/bin/env bash
# Validate the Metal GPU backend against the CPU build of GROMACS.
#
#   scripts/validate-metal.sh [--cpu-gmx PATH] [--metal-gmx PATH] [--workdir DIR]
#
# Builds a 12k-atom SPC/E water box, makes a short CPU trajectory, then reruns its
# frames with each non-bonded kernel flavour on the CPU and on the Metal GPU and
# compares LJ and Coulomb energies frame by frame, plus the pressure of a step-0
# run (which checks forces through the virial). For the flavours with PME
# electrostatics it then runs PME on the GPU too, and compares the reciprocal
# energy, the pressure and every atom's force with the CPU. The reference runs use the CPU
# build (./install, from scripts/build.sh) if present, else the Metal build
# itself with -nb cpu, which runs the same CPU SIMD kernels.
#   scripts/build.sh --metal    (Metal, ./install-metal)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CPU_GMX=""
METAL_GMX="$ROOT/install-metal/bin/gmx"
WORK=""
THREADS="${THREADS:-$(( $(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo 8) ))}"
ETOL="${ETOL:-2e-5}"   # max relative energy difference
FTOL="${FTOL:-2e-5}"   # max RMS relative force difference
PTOL="${PTOL:-0.5}"    # max pressure difference in bar

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu-gmx)   CPU_GMX="$2"; shift 2 ;;
    --metal-gmx) METAL_GMX="$2"; shift 2 ;;
    --workdir)   WORK="$2"; shift 2 ;;
    -h|--help)   sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
if [[ -z "$CPU_GMX" ]]; then
  if [[ -x "$ROOT/install/bin/gmx" ]]; then CPU_GMX="$ROOT/install/bin/gmx"; else CPU_GMX="$METAL_GMX"; fi
fi
[[ -x "$CPU_GMX" && -x "$METAL_GMX" ]] || { echo "Need $METAL_GMX (scripts/build.sh --metal)" >&2; exit 1; }
abspath() { echo "$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; }
CPU_GMX="$(abspath "$CPU_GMX")"; METAL_GMX="$(abspath "$METAL_GMX")"
echo "Reference: $CPU_GMX (-nb cpu)"
echo "Metal:     $METAL_GMX (-nb gpu)"
"$METAL_GMX" --version 2>/dev/null | grep -q "GPU support: *Metal" || { echo "$METAL_GMX is not a Metal build" >&2; exit 1; }
WORK="${WORK:-$(mktemp -d -t gmx-metal-validate)}"
mkdir -p "$WORK" && cd "$WORK"
echo "Working in $WORK"

C() { "$CPU_GMX" "$@" -quiet; }
M() { "$METAL_GMX" "$@" -quiet; }
run() { local log="$1"; shift; "$@" > "$log" 2>&1 || { echo "FAILED: $*  (see $WORK/$log)" >&2; tail -20 "$log" >&2; exit 1; }; }

# --- system: SPC/E water, energy-minimized, 2 ps NVT trajectory -------------------
run solvate.log C solvate -cs spc216 -box 5 5 5 -o water.gro
NW=$(grep -c OW water.gro)
for ff in oplsaa amber99sb-ildn; do
  printf '#include "%s.ff/forcefield.itp"\n#include "%s.ff/spce.itp"\n[ system ]\nwater\n[ molecules ]\nSOL %s\n' \
    "$ff" "$ff" "$NW" > "$ff.top"
done
cat > em.mdp <<'MDP'
integrator = steep
nsteps = 2000
emtol = 500
cutoff-scheme = Verlet
coulombtype = PME
MDP
cat > traj.mdp <<'MDP'
integrator = md
dt = 0.002
nsteps = 1000
nstxout = 200
cutoff-scheme = Verlet
coulombtype = PME
tcoupl = v-rescale
tc-grps = System
tau-t = 0.1
ref-t = 300
gen-vel = yes
gen-temp = 300
gen-seed = 1234
constraints = h-bonds
MDP
run em-grompp.log C grompp -f em.mdp -c water.gro -p oplsaa.top -o em.tpr
run em.log C mdrun -s em.tpr -deffnm em -ntmpi 1 -ntomp "$THREADS"
run traj-grompp.log C grompp -f traj.mdp -c em.gro -p oplsaa.top -o traj.tpr
run traj.log C mdrun -s traj.tpr -deffnm traj -ntmpi 1 -ntomp "$THREADS"

# --- is there a compatible Metal GPU? (exit 77 = skipped, e.g. on a VM without one)
"$METAL_GMX" mdrun -s traj.tpr -deffnm probe -nsteps 0 -nb auto -ntmpi 1 -ntomp "$THREADS" -quiet > probe.out 2>&1 || true
if ! grep -q "1 compatible GPU" probe.log 2>/dev/null; then
  echo "SKIPPED: no compatible Metal GPU found:"; grep -A3 "GPU info" probe.log 2>/dev/null || tail -5 probe.out
  exit 77
fi
grep -A1 "GPU info" probe.log | tail -1

# --- flavours: name | topology | mdp lines -----------------------------------------
BASE=$'integrator = md\nnstcalcenergy = 1\nnstenergy = 1\ncutoff-scheme = Verlet\nconstraints = h-bonds'
FLAVOURS=(
  "ewald|oplsaa|coulombtype = PME;rcoulomb = 1.0;rvdw = 1.0"
  "ewald-twin|oplsaa|coulombtype = PME;rcoulomb = 1.2;rvdw = 1.0;fourierspacing = 0.14"
  "reaction-field|oplsaa|coulombtype = Reaction-Field;epsilon-rf = 0;rcoulomb = 1.1;rvdw = 1.1"
  "cut-off|oplsaa|coulombtype = Cut-off;rcoulomb = 1.1;rvdw = 1.1"
  "force-switch|oplsaa|coulombtype = PME;rcoulomb = 1.1;rvdw = 1.1;vdw-modifier = Force-switch;rvdw-switch = 0.9"
  "potential-switch|oplsaa|coulombtype = PME;rcoulomb = 1.1;rvdw = 1.1;vdw-modifier = Potential-switch;rvdw-switch = 0.9"
  "lj-pme|oplsaa|coulombtype = PME;vdwtype = PME;rcoulomb = 1.0;rvdw = 1.0"
  "ewald-LB|amber99sb-ildn|coulombtype = PME;rcoulomb = 1.0;rvdw = 1.0"
  "lj-pme-LB|amber99sb-ildn|coulombtype = PME;vdwtype = PME;rcoulomb = 1.0;rvdw = 1.0;lj-pme-comb-rule = Lorentz-Berthelot"
)

energies() { printf 'LJ-(SR)\nCoulomb-(SR)\n\n' | C energy -f "$1" -o "$2" -xvg none > /dev/null 2>&1; }
pressure() { printf 'Pres-XX\nPres-YY\nPres-ZZ\n\n' | C energy -f "$1" -o "$2" -xvg none > /dev/null 2>&1; }
recip() { printf 'Coul.-recip.\n\n' | C energy -f "$1" -o "$2" -xvg none > /dev/null 2>&1; }
forces() { C dump -f "$1" 2>/dev/null | awk '/^ *f\[/ { sub(/.*=\{/, ""); gsub(/[{},]/, " "); print $1, $2, $3 }' > "$2"; }
maxpdiff() {
  paste "$1" "$2" | awk '
      function abs(v) { return v < 0 ? -v : v }
      { for (i = 2; i <= 4; i++) { d = abs($i - $(i+4)); if (d > m) m = d } } END { printf "%.3f\n", m }'
}

FAIL=0
printf '%-17s %12s %14s %14s  %s\n' flavour "rel dLJ" "rel dCoul" "dP (bar)" result
for entry in "${FLAVOURS[@]}"; do
  IFS='|' read -r name top lines <<< "$entry"
  printf '%s\n%s\n' "$BASE" "${lines//;/$'\n'}" > "$name.mdp"
  printf 'nsteps = 0\nnstfout = 1\n' | cat "$name.mdp" - > "$name-s0.mdp"
  run "$name-grompp.log" C grompp -f "$name.mdp" -c em.gro -p "$top.top" -o "$name.tpr" -maxwarn 2
  run "$name-s0-grompp.log" C grompp -f "$name-s0.mdp" -c em.gro -p "$top.top" -o "$name-s0.tpr" -maxwarn 2
  run "$name-rc.log" C mdrun -s "$name.tpr" -rerun traj.trr -deffnm "$name-rc" -nb cpu -ntmpi 1 -ntomp "$THREADS"
  run "$name-rg.log" M mdrun -s "$name.tpr" -rerun traj.trr -deffnm "$name-rg" -nb gpu -pme cpu -ntmpi 1 -ntomp "$THREADS"
  run "$name-pc.log" C mdrun -s "$name-s0.tpr" -deffnm "$name-pc" -nb cpu -ntmpi 1 -ntomp "$THREADS"
  run "$name-pg.log" M mdrun -s "$name-s0.tpr" -deffnm "$name-pg" -nb gpu -pme cpu -ntmpi 1 -ntomp "$THREADS"
  grep -q "1 GPU selected" "$name-rg.log" || { echo "$name: the Metal run did not use the GPU" >&2; exit 1; }
  energies "$name-rc.edr" "$name-rc.xvg"; energies "$name-rg.edr" "$name-rg.xvg"
  pressure "$name-pc.edr" "$name-pc.xvg"; pressure "$name-pg.edr" "$name-pg.xvg"
  read -r dlj dc < <(paste "$name-rc.xvg" "$name-rg.xvg" | awk '
      function abs(v) { return v < 0 ? -v : v }
      { a = abs($2-$5)/abs($2); b = abs($3-$6)/abs($3); if (a > mlj) mlj = a; if (b > mc) mc = b }
      END { printf "%.2e %.2e\n", mlj, mc }')
  dp=$(maxpdiff "$name-pc.xvg" "$name-pg.xvg")
  ok=$(awk -v a="$dlj" -v b="$dc" -v p="$dp" -v et="$ETOL" -v pt="$PTOL" 'BEGIN { print (a <= et && b <= et && p <= pt) ? "ok" : "FAIL" }')
  [[ "$ok" == ok ]] || FAIL=1
  printf '%-17s %12s %14s %14s  %s\n' "$name" "$dlj" "$dc" "$dp" "$ok"
done

# --- PME on the GPU (electrostatics only: PME on the GPU does not do LJ-PME) -------
echo
printf '%-17s %12s %14s %14s  %s\n' "PME on GPU" "rel dRecip" "rms rel dF" "dP (bar)" result
for entry in "${FLAVOURS[@]}"; do
  IFS='|' read -r name top lines <<< "$entry"
  [[ "$lines" == *"coulombtype = PME"* && "$lines" != *"vdwtype = PME"* ]] || continue
  run "$name-rp.log" M mdrun -s "$name.tpr" -rerun traj.trr -deffnm "$name-rp" -nb gpu -pme gpu -ntmpi 1 -ntomp "$THREADS"
  run "$name-pp.log" M mdrun -s "$name-s0.tpr" -deffnm "$name-pp" -nb gpu -pme gpu -notunepme -ntmpi 1 -ntomp "$THREADS"
  grep -q "PME tasks will do all aspects on the GPU" "$name-pp.log" || { echo "$name: PME did not run on the GPU" >&2; exit 1; }
  recip "$name-rc.edr" "$name-rc-recip.xvg"; recip "$name-rp.edr" "$name-rp-recip.xvg"
  pressure "$name-pp.edr" "$name-pp.xvg"
  forces "$name-pc.trr" "$name-pc-f.txt"; forces "$name-pp.trr" "$name-pp-f.txt"
  drecip=$(paste "$name-rc-recip.xvg" "$name-rp-recip.xvg" | awk '
      function abs(v) { return v < 0 ? -v : v }
      { a = abs($2-$4)/abs($2); if (a > m) m = a } END { printf "%.2e\n", m }')
  df=$(paste "$name-pc-f.txt" "$name-pp-f.txt" | awk '
      { for (i = 1; i <= 3; i++) { d = $i - $(i+3); num += d*d; den += $i*$i } }
      END { if (NR == 0 || den == 0) print "nan"; else printf "%.2e\n", sqrt(num/den) }')
  dp=$(maxpdiff "$name-pc.xvg" "$name-pp.xvg")
  ok=$(awk -v a="$drecip" -v f="$df" -v p="$dp" -v et="$ETOL" -v ft="$FTOL" -v pt="$PTOL" 'BEGIN { print (a <= et && f <= ft && p <= pt) ? "ok" : "FAIL" }')
  [[ "$ok" == ok ]] || FAIL=1
  printf '%-17s %12s %14s %14s  %s\n' "$name" "$drecip" "$df" "$dp" "$ok"
done
exit $FAIL
