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
# energy, the pressure and every atom's force with the CPU. With -reprod (non-bonded
# interactions on the GPU, summed in fixed point) it compares the same with the CPU
# and checks that two identical runs give identical bytes, first with PME on the
# CPU, then with PME on the GPU (fixed-point spreading). Then it checks bonded
# interactions on the GPU (-bonded gpu vs -bonded cpu, on solvated lysozyme with
# three force fields: every bonded type the GPU does) and the GPU update (-update gpu
# vs -update cpu, 20 steps with SETTLE, LINCS and T- and P-coupling), each also with
# -reprod, which must repeat byte for byte. Last, free-energy perturbed pairs with
# -nbfe gpu -reprod vs -nbfe cpu (PME and reaction field), which must repeat too.
# Before that, the update systems in three thread-MPI rank layouts (domain
# decomposition, a separate PME rank), each also with -reprod.
# The reference runs use the CPU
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
BTOL="${BTOL:-5e-5}"   # max relative bonded energy difference (the log prints 6 digits)
XTOL="${XTOL:-1e-4}"   # max coordinate difference after 20 steps, nm
VTOL="${VTOL:-1e-3}"   # max RMS velocity difference after 20 steps, relative to RMS v

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu-gmx)   CPU_GMX="$2"; shift 2 ;;
    --metal-gmx) METAL_GMX="$2"; shift 2 ;;
    --workdir)   WORK="$2"; shift 2 ;;
    -h|--help)   sed -n '2,23p' "$0"; exit 0 ;;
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
# run NAME.log CMD...: CMD's output goes to NAME.out, so that it does not write over
# mdrun's own NAME.log when NAME is also mdrun's -deffnm.
run() {
  local out="${1%.log}.out" log="$1" code=0; shift
  "$@" > "$out" 2>&1 || code=$?
  if (( code != 0 )); then
    echo "FAILED (exit $code): $*  (see $WORK/$out and $WORK/$log)" >&2; tail -20 "$out" >&2; exit 1
  fi
}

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
  # -update cpu: the step-0 pressure is to check the non-bonded virial, not the GPU
  # constraint virial (the update section below checks that)
  run "$name-pg.log" M mdrun -s "$name-s0.tpr" -deffnm "$name-pg" -nb gpu -pme cpu -update cpu -ntmpi 1 -ntomp "$THREADS"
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
  run "$name-pp.log" M mdrun -s "$name-s0.tpr" -deffnm "$name-pp" -nb gpu -pme gpu -update cpu -notunepme -ntmpi 1 -ntomp "$THREADS"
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

# --- reproducible mode (-reprod): order-independent non-bonded sums on the GPU -------
# Same comparisons with the CPU as above; then the rerun is repeated, and both runs
# must write identical energy files, and two step-0 runs identical forces.
echo
printf '%-17s %12s %14s %14s %10s %10s  %s\n' "-reprod" "rel dLJ" "rel dCoul" "rms rel dF" "dP (bar)" identical result
for entry in "${FLAVOURS[@]}"; do
  IFS='|' read -r name top lines <<< "$entry"
  for r in 1 2; do
    run "$name-rr$r.log" M mdrun -s "$name.tpr" -rerun traj.trr -deffnm "$name-rr$r" -nb gpu -pme cpu -reprod -ntmpi 1 -ntomp "$THREADS"
    run "$name-pr$r.log" M mdrun -s "$name-s0.tpr" -deffnm "$name-pr$r" -nb gpu -pme cpu -reprod -update cpu -ntmpi 1 -ntomp "$THREADS"
  done
  grep -q "1 GPU selected" "$name-rr1.log" || { echo "$name: the -reprod run did not use the GPU" >&2; exit 1; }
  energies "$name-rr1.edr" "$name-rr1.xvg"; pressure "$name-pr1.edr" "$name-pr1.xvg"
  forces "$name-pc.trr" "$name-pc-f.txt"; forces "$name-pr1.trr" "$name-pr1-f.txt"; forces "$name-pr2.trr" "$name-pr2-f.txt"
  read -r dlj dc < <(paste "$name-rc.xvg" "$name-rr1.xvg" | awk '
      function abs(v) { return v < 0 ? -v : v }
      { a = abs($2-$5)/abs($2); b = abs($3-$6)/abs($3); if (a > mlj) mlj = a; if (b > mc) mc = b }
      END { printf "%.2e %.2e\n", mlj, mc }')
  df=$(paste "$name-pc-f.txt" "$name-pr1-f.txt" | awk '
      { for (i = 1; i <= 3; i++) { d = $i - $(i+3); num += d*d; den += $i*$i } }
      END { if (NR == 0 || den == 0) print "nan"; else printf "%.2e\n", sqrt(num/den) }')
  dp=$(maxpdiff "$name-pc.xvg" "$name-pr1.xvg")
  same=no
  cmp -s "$name-rr1.edr" "$name-rr2.edr" && cmp -s "$name-pr1-f.txt" "$name-pr2-f.txt" && [[ -s "$name-pr1-f.txt" ]] && same=yes
  ok=$(awk -v a="$dlj" -v b="$dc" -v f="$df" -v p="$dp" -v s="$same" -v et="$ETOL" -v ft="$FTOL" -v pt="$PTOL" \
           'BEGIN { print (a <= et && b <= et && f <= ft && p <= pt && s == "yes") ? "ok" : "FAIL" }')
  [[ "$ok" == ok ]] || FAIL=1
  printf '%-17s %12s %14s %14s %10s %10s  %s\n' "$name" "$dlj" "$dc" "$df" "$dp" "$same" "$ok"
done

# --- -reprod with PME on the GPU: fixed-point spreading, fixed-order solve sums ------
echo
printf '%-17s %12s %14s %14s %10s %10s  %s\n' "-reprod, PME GPU" "rel dRecip" "rms rel dF" "dP (bar)" "" identical result
for entry in "${FLAVOURS[@]}"; do
  IFS='|' read -r name top lines <<< "$entry"
  [[ "$lines" == *"coulombtype = PME"* && "$lines" != *"vdwtype = PME"* ]] || continue
  for r in 1 2; do
    run "$name-rq$r.log" M mdrun -s "$name.tpr" -rerun traj.trr -deffnm "$name-rq$r" -nb gpu -pme gpu -reprod -ntmpi 1 -ntomp "$THREADS"
    run "$name-pq$r.log" M mdrun -s "$name-s0.tpr" -deffnm "$name-pq$r" -nb gpu -pme gpu -reprod -update cpu -ntmpi 1 -ntomp "$THREADS"
  done
  grep -q "PME tasks will do all aspects on the GPU" "$name-pq1.log" || { echo "$name: PME did not run on the GPU with -reprod" >&2; exit 1; }
  recip "$name-rq1.edr" "$name-rq1-recip.xvg"; pressure "$name-pq1.edr" "$name-pq1.xvg"
  forces "$name-pq1.trr" "$name-pq1-f.txt"; forces "$name-pq2.trr" "$name-pq2-f.txt"
  drecip=$(paste "$name-rc-recip.xvg" "$name-rq1-recip.xvg" | awk '
      function abs(v) { return v < 0 ? -v : v }
      { a = abs($2-$4)/abs($2); if (a > m) m = a } END { printf "%.2e\n", m }')
  df=$(paste "$name-pc-f.txt" "$name-pq1-f.txt" | awk '
      { for (i = 1; i <= 3; i++) { d = $i - $(i+3); num += d*d; den += $i*$i } }
      END { if (NR == 0 || den == 0) print "nan"; else printf "%.2e\n", sqrt(num/den) }')
  dp=$(maxpdiff "$name-pc.xvg" "$name-pq1.xvg")
  same=no
  cmp -s "$name-rq1.edr" "$name-rq2.edr" && cmp -s "$name-pq1-f.txt" "$name-pq2-f.txt" && [[ -s "$name-pq1-f.txt" ]] && same=yes
  ok=$(awk -v a="$drecip" -v f="$df" -v p="$dp" -v s="$same" -v et="$ETOL" -v ft="$FTOL" -v pt="$PTOL" \
           'BEGIN { print (a <= et && f <= ft && p <= pt && s == "yes") ? "ok" : "FAIL" }')
  [[ "$ok" == ok ]] || FAIL=1
  printf '%-17s %12s %14s %14s %10s %10s  %s\n' "$name" "$drecip" "$df" "$dp" "" "$same" "$ok"
done

# --- bonded interactions on the GPU: solvated lysozyme, three force fields ---------
# Between them: bonds, angles, Urey-Bradley, proper, periodic improper, improper and
# Ryckaert-Bellemans dihedrals, and LJ-14/Coulomb-14 pairs.
PDB="$ROOT/gromacs/src/testutils/simulationdatabase/lysozyme.pdb"
cat > lyso-em.mdp <<'MDP'
integrator = steep
nsteps = 300
emtol = 500
cutoff-scheme = Verlet
coulombtype = PME
MDP
printf '%s\nnsteps = 0\nnstfout = 1\nconstraints = none\ncoulombtype = PME\nrcoulomb = 1.0\nrvdw = 1.0\n' "$BASE" \
  | grep -v '^constraints = h-bonds' > lyso-s0.mdp
# term name | log name: the bonded terms of the energy file
bondedterms() { awk '
    /Energies \(kJ\/mol\)/ { e = 1; next }
    e && NF == 0 && n > 0 { exit }
    e && have { for (i = 1; i <= NF; i++) print names[i] "|" $i; have = 0; n++; next }
    e { split("", names); for (i = 0; 15 * i < length($0); i++) { t = substr($0, 15 * i + 1, 15); gsub(/^ +| +$/, "", t); names[i + 1] = t }; have = 1 }' "$1" \
  | grep -E '^(Bond|Angle|U-B|Proper Dih\.|Improper Dih\.|Per\. Imp\. Dih\.|Ryckaert-Bell\.|LJ-14|Coulomb-14)\|'; }
echo
printf '%-17s %12s %14s %14s  %s\n' "bonded on GPU" "rel dBonded" "rms rel dF" "terms" result
for ff in amber99sb-ildn charmm27 oplsaa; do
  water=tip3p; [[ "$ff" == oplsaa ]] && water=spce
  mkdir -p "lyso-$ff"
  (
    cd "lyso-$ff"
    run pdb2gmx.log C pdb2gmx -f "$PDB" -o prot.gro -p topol.top -ff "$ff" -water "$water" -ignh
    run editconf.log C editconf -f prot.gro -o box.gro -d 0.9 -bt dodecahedron
    run solvate.log C solvate -cp box.gro -cs spc216 -o solv.gro -p topol.top
    run em-grompp.log C grompp -f ../lyso-em.mdp -c solv.gro -p topol.top -o em.tpr -maxwarn 2
    run em.log C mdrun -s em.tpr -deffnm em -ntmpi 1 -ntomp "$THREADS"
    run s0-grompp.log C grompp -f ../lyso-s0.mdp -c em.gro -p topol.top -o s0.tpr -maxwarn 2
    for b in cpu gpu; do
      run "s0-$b.out" M mdrun -s s0.tpr -deffnm "s0-$b" -nb gpu -pme gpu -bonded "$b" -notunepme -ntmpi 1 -ntomp "$THREADS"
    done
    # -reprod: fixed-point bonded sums; two runs must give identical bytes
    for r in 1 2; do
      run "s0-reprod$r.out" M mdrun -s s0.tpr -deffnm "s0-reprod$r" -nb gpu -pme gpu -bonded gpu -reprod -ntmpi 1 -ntomp "$THREADS"
    done
  )
  d="lyso-$ff"
  grep -q "most bonded interactions on the GPU" "$d/s0-gpu.log" || { echo "$ff: bonded interactions did not run on the GPU" >&2; exit 1; }
  bondedterms "$d/s0-cpu.log" > "$d/bonded-cpu.txt"; bondedterms "$d/s0-gpu.log" > "$d/bonded-gpu.txt"
  nterms=$(wc -l < "$d/bonded-cpu.txt" | tr -d ' ')
  db=$(paste -d'|' "$d/bonded-cpu.txt" "$d/bonded-gpu.txt" | awk -F'|' '
      function abs(v) { return v < 0 ? -v : v }
      $1 != $3 { print "mismatch"; exit } { a = abs($2-$4)/abs($2); if (a > m) m = a } END { printf "%.2e\n", m }')
  forces "$d/s0-cpu.trr" "$d/f-cpu.txt"; forces "$d/s0-gpu.trr" "$d/f-gpu.txt"
  df=$(paste "$d/f-cpu.txt" "$d/f-gpu.txt" | awk '
      { for (i = 1; i <= 3; i++) { x = $i - $(i+3); num += x*x; den += $i*$i } }
      END { if (NR == 0 || den == 0) print "nan"; else printf "%.2e\n", sqrt(num/den) }')
  ok=$(awk -v a="$db" -v f="$df" -v bt="$BTOL" -v ft="$FTOL" -v n="$nterms" 'BEGIN { print (a != "mismatch" && n >= 6 && a <= bt && f <= ft) ? "ok" : "FAIL" }')
  [[ "$ok" == ok ]] || FAIL=1
  printf '%-17s %12s %14s %14s  %s\n' "$ff" "$db" "$df" "$nterms" "$ok"
  # the same comparison with -reprod, which must also repeat byte for byte
  grep -q "most bonded interactions on the GPU" "$d/s0-reprod1.log" || { echo "$ff: -reprod bonded interactions did not run on the GPU" >&2; exit 1; }
  bondedterms "$d/s0-reprod1.log" > "$d/bonded-reprod.txt"
  db=$(paste -d'|' "$d/bonded-cpu.txt" "$d/bonded-reprod.txt" | awk -F'|' '
      function abs(v) { return v < 0 ? -v : v }
      $1 != $3 { print "mismatch"; exit } { a = abs($2-$4)/abs($2); if (a > m) m = a } END { printf "%.2e\n", m }')
  forces "$d/s0-reprod1.trr" "$d/f-reprod1.txt"; forces "$d/s0-reprod2.trr" "$d/f-reprod2.txt"
  df=$(paste "$d/f-cpu.txt" "$d/f-reprod1.txt" | awk '
      { for (i = 1; i <= 3; i++) { x = $i - $(i+3); num += x*x; den += $i*$i } }
      END { if (NR == 0 || den == 0) print "nan"; else printf "%.2e\n", sqrt(num/den) }')
  same=no
  cmp -s "$d/s0-reprod1.edr" "$d/s0-reprod2.edr" && cmp -s "$d/f-reprod1.txt" "$d/f-reprod2.txt" && [[ -s "$d/f-reprod1.txt" ]] && same=yes
  ok=$(awk -v a="$db" -v f="$df" -v bt="$BTOL" -v ft="$FTOL" -v s="$same" 'BEGIN { print (a != "mismatch" && a <= bt && f <= ft && s == "yes") ? "ok" : "FAIL" }')
  [[ "$ok" == ok ]] || FAIL=1
  printf '%-17s %12s %14s %14s  %s\n' "  -reprod" "$db" "$df" "identical $same" "$ok"
done

# --- update and constraints on the GPU: 20 steps, compared with -update cpu ---------
# Both runs do everything else on the GPU; the difference is the integrator, SETTLE,
# LINCS and the coupling, and stays at float rounding for these few steps.
lastframe() {  # gmx dump of a .trr -> "x y z vx vy vz" per atom of the last frame
  C dump -f "$1" 2>/dev/null | awk '
      / frame [0-9]+:$/ { n++; i = 0; j = 0 }
      /^ *x\[/ { sub(/.*=\{/, ""); gsub(/[{},]/, " "); x[n, i++] = $1 " " $2 " " $3 }
      /^ *v\[/ { sub(/.*=\{/, ""); gsub(/[{},]/, " "); v[n, j++] = $1 " " $2 " " $3 }
      END { for (k = 0; k < i; k++) print x[n, k], v[n, k] }'; }
UPDBASE=$'integrator = md\ndt = 0.002\nnsteps = 20\nnstxout = 20\nnstvout = 20\nnstcalcenergy = 1\nnstenergy = 1\ncutoff-scheme = Verlet\ncoulombtype = PME\nrcoulomb = 1.0\nrvdw = 1.0\nconstraints = h-bonds\nnstlist = 10\nverlet-buffer-tolerance = -1\nrlist = 1.1\ngen-vel = yes\ngen-temp = 300\ngen-seed = 3\nld-seed = 5'
UPDATES=(
  "water-settle|.|em.gro|oplsaa.top|tcoupl = v-rescale;tc-grps = System;tau-t = 0.1;ref-t = 300;pcoupl = C-rescale;tau-p = 1;ref-p = 1;compressibility = 4.5e-5;nstpcouple = 5"
  "water-pr|.|em.gro|oplsaa.top|tcoupl = berendsen;tc-grps = System;tau-t = 0.1;ref-t = 300;pcoupl = Parrinello-Rahman;tau-p = 1;ref-p = 1;compressibility = 4.5e-5"
  "lyso-lincs|lyso-amber99sb-ildn|em.gro|topol.top|tcoupl = v-rescale;tc-grps = Protein Water;tau-t = 0.1 0.1;ref-t = 300 300"
)
echo
printf '%-17s %12s %14s %14s  %s\n' "update on GPU" "max dx (nm)" "rms dv/rms v" "dP (bar)" result
for entry in "${UPDATES[@]}"; do
  IFS='|' read -r name dir gro top lines <<< "$entry"
  printf '%s\n%s\n' "$UPDBASE" "${lines//;/$'\n'}" > "$name.mdp"
  run "$name-grompp.log" C grompp -f "$name.mdp" -c "$dir/$gro" -p "$dir/$top" -o "$name.tpr" -maxwarn 2
  for u in cpu gpu; do
    run "$name-$u.out" M mdrun -s "$name.tpr" -deffnm "$name-$u" -nb gpu -pme gpu -update "$u" -notunepme -ntmpi 1 -ntomp "$THREADS"
  done
  # -reprod: order-independent LINCS and virial sums; two runs must give identical bytes
  for r in 1 2; do
    run "$name-reprod$r.out" M mdrun -s "$name.tpr" -deffnm "$name-reprod$r" -nb gpu -pme gpu -update gpu -reprod -ntmpi 1 -ntomp "$THREADS"
  done
  grep -q "update and constrain coordinates on the GPU" "$name-gpu.log" || { echo "$name: the update did not run on the GPU" >&2; exit 1; }
  lastframe "$name-cpu.trr" > "$name-cpu.txt"; lastframe "$name-gpu.trr" > "$name-gpu.txt"
  read -r dx dv < <(paste "$name-cpu.txt" "$name-gpu.txt" | awk '
      { d = 0; for (i = 1; i <= 3; i++) d += ($i - $(i+6))^2; d = sqrt(d); if (d > mx) mx = d
        for (i = 4; i <= 6; i++) { num += ($i - $(i+6))^2; den += $i^2 } }
      END { if (NR == 0 || den == 0) print "nan nan"; else printf "%.2e %.2e\n", mx, sqrt(num/den) }')
  pressure "$name-cpu.edr" "$name-cpu-p.xvg"; pressure "$name-gpu.edr" "$name-gpu-p.xvg"
  dp=$(maxpdiff "$name-cpu-p.xvg" "$name-gpu-p.xvg")
  ok=$(awk -v x="$dx" -v v="$dv" -v xt="$XTOL" -v vt="$VTOL" 'BEGIN { print (x != "nan" && x <= xt && v <= vt) ? "ok" : "FAIL" }')
  [[ "$ok" == ok ]] || FAIL=1
  printf '%-17s %12s %14s %14s  %s\n' "$name" "$dx" "$dv" "$dp" "$ok"
  # the same comparison with -reprod, which must also repeat byte for byte
  grep -q "update and constrain coordinates on the GPU" "$name-reprod1.log" || { echo "$name: the -reprod update did not run on the GPU" >&2; exit 1; }
  lastframe "$name-reprod1.trr" > "$name-reprod1.txt"; lastframe "$name-reprod2.trr" > "$name-reprod2.txt"
  read -r dx dv < <(paste "$name-cpu.txt" "$name-reprod1.txt" | awk '
      { d = 0; for (i = 1; i <= 3; i++) d += ($i - $(i+6))^2; d = sqrt(d); if (d > mx) mx = d
        for (i = 4; i <= 6; i++) { num += ($i - $(i+6))^2; den += $i^2 } }
      END { if (NR == 0 || den == 0) print "nan nan"; else printf "%.2e %.2e\n", mx, sqrt(num/den) }')
  pressure "$name-reprod1.edr" "$name-reprod1-p.xvg"
  dp=$(maxpdiff "$name-cpu-p.xvg" "$name-reprod1-p.xvg")
  same=no
  cmp -s "$name-reprod1.edr" "$name-reprod2.edr" && cmp -s "$name-reprod1.txt" "$name-reprod2.txt" && [[ -s "$name-reprod1.txt" ]] && same=yes
  ok=$(awk -v x="$dx" -v v="$dv" -v xt="$XTOL" -v vt="$VTOL" -v s="$same" 'BEGIN { print (x != "nan" && x <= xt && v <= vt && s == "yes") ? "ok" : "FAIL" }')
  [[ "$ok" == ok ]] || FAIL=1
  printf '%-17s %12s %14s %14s  %s\n' "  -reprod" "$dx" "$dv" "$dp" "$ok (identical $same)"
done
# --- several thread-MPI ranks: domain decomposition and a separate PME rank ---------
# The update systems again, in three rank layouts, all on the one GPU: two PP domains
# (PME on the CPU), one PP rank and a PME rank on the GPU, and two PP domains with a
# PME rank. 20 steps are compared with the single-rank -update cpu run, and -reprod
# runs of each layout must repeat byte for byte. Domain decomposition may write
# molecules in another periodic image, so positions are compared by minimum image.
lastbox() {  # the 9 box components of the last frame of a .trr
  C dump -f "$1" 2>/dev/null | awk '/^ *box \(3x3\):/ { n = 0; next }
      /^ *box\[/ { sub(/.*=\{/, ""); gsub(/[{},]/, " "); b[n++] = $1 " " $2 " " $3 } END { print b[0], b[1], b[2] }'; }
compareframes() {  # ref.txt test.txt "box" -> "max dx (minimum image)" "rms dv/rms v"
  paste "$1" "$2" | awk -v box="$3" '
      BEGIN { split(box, b, " "); for (k = 0; k < 3; k++) for (j = 0; j < 3; j++) B[k, j] = b[3*k + j + 1] }
      function rnd(v) { return v < 0 ? -int(-v + 0.5) : int(v + 0.5) }
      { for (i = 1; i <= 3; i++) t[i-1] = $i - $(i+6)
        for (k = 2; k >= 0; k--) { s = rnd(t[k] / B[k, k]); for (j = 0; j < 3; j++) t[j] -= s * B[k, j] }
        d = sqrt(t[0]^2 + t[1]^2 + t[2]^2); if (d > mx) mx = d
        for (i = 4; i <= 6; i++) { num += ($i - $(i+6))^2; den += $i^2 } }
      END { if (NR == 0 || den == 0) print "nan nan"; else printf "%.2e %.2e\n", mx, sqrt(num/den) }'; }
LAYOUTS=(
  "2 domains|2|0|-pme cpu"
  "PP + PME rank|2|1|-pme gpu"
  "2 dom. + PME rank|3|1|-pme gpu"
)
echo
printf '%-24s %12s %14s %10s  %s\n' "several ranks" "max dx (nm)" "rms dv/rms v" "dP (bar)" result
for name in water-settle lyso-lincs; do
  box=$(lastbox "$name-cpu.trr")
  for layout in "${LAYOUTS[@]}"; do
    IFS='|' read -r label nr npme pmeflag <<< "$layout"
    tag="$name-r$nr-$npme"
    nt=$(( THREADS / nr )); (( nt >= 1 )) || nt=1
    run "$tag.out" M mdrun -s "$name.tpr" -deffnm "$tag" -nb gpu $pmeflag -update gpu -notunepme -ntmpi "$nr" -npme "$npme" -ntomp "$nt"
    for r in 1 2; do
      run "$tag-reprod$r.out" M mdrun -s "$name.tpr" -deffnm "$tag-reprod$r" -nb gpu $pmeflag -update gpu -reprod -notunepme -ntmpi "$nr" -npme "$npme" -ntomp "$nt"
    done
    grep -q "update and constrain coordinates on the GPU" "$tag.log" || { echo "$tag: the update did not run on the GPU" >&2; exit 1; }
    grep -q "separate PME ranks $npme" "$tag.log" || { echo "$tag: not the requested rank layout" >&2; exit 1; }
    lastframe "$tag.trr" > "$tag.txt"
    read -r dx dv < <(compareframes "$name-cpu.txt" "$tag.txt" "$box")
    pressure "$tag.edr" "$tag-p.xvg"
    dp=$(maxpdiff "$name-cpu-p.xvg" "$tag-p.xvg")
    lastframe "$tag-reprod1.trr" > "$tag-reprod1.txt"; lastframe "$tag-reprod2.trr" > "$tag-reprod2.txt"
    read -r rdx rdv < <(compareframes "$name-cpu.txt" "$tag-reprod1.txt" "$box")
    same=no
    cmp -s "$tag-reprod1.edr" "$tag-reprod2.edr" && cmp -s "$tag-reprod1.txt" "$tag-reprod2.txt" && [[ -s "$tag-reprod1.txt" ]] && same=yes
    ok=$(awk -v x="$dx" -v v="$dv" -v rx="$rdx" -v rv="$rdv" -v xt="$XTOL" -v vt="$VTOL" -v s="$same" \
      'BEGIN { print (x != "nan" && x <= xt && v <= vt && rx != "nan" && rx <= xt && rv <= vt && s == "yes") ? "ok" : "FAIL" }')
    [[ "$ok" == ok ]] || FAIL=1
    printf '%-24s %12s %14s %10s  %s\n' "${name%%-*} $label" "$dx" "$dv" "$dp" "$ok (-reprod identical $same)"
  done
done
# --- free-energy pairs on the GPU with -reprod: 64 copies of the "relative" test ----
# system (an asparagine with perturbed charges and LJ types, in water; soft-core,
# foreign lambdas). Step 0 with -nbfe gpu -reprod vs -nbfe cpu: forces, the LJ and
# Coulomb energies, dV/dl and the foreign-lambda energy differences; then two 20-step
# runs must repeat byte for byte. (The virial is not compared: with reaction field
# upstream's CPU free-energy path gets Vir-YY wrong in triclinic boxes; see phase 7.)
FEPDB="$ROOT/gromacs/src/testutils/simulationdatabase/freeenergy/relative"
mkdir -p fep
run fep/genconf.log C genconf -f "$FEPDB/conf.gro" -o fep/conf.gro -nbox 4 4 4
awk '/^\[ *molecules *\]/ { print; for (i = 0; i < 64; i++) print "ASN 1\nSOL 56"; exit } { print }' \
  "$FEPDB/topol.top" > fep/topol.top
sed -e 's/^nsteps .*/nsteps = 20/' "$FEPDB/grompp.mdp" > fep/pme.mdp
sed -e 's/^coulomb_type .*/coulomb_type = reaction-field/' -e 's/^coulomb-modifier .*/coulomb-modifier = Potential-shift/' \
  fep/pme.mdp > fep/rf.mdp
# term|value of the first energy frame, and "dH|value" for each foreign-lambda energy difference
edrterms() { M dump -e "$1" 2>/dev/null | awk '
    /Component +Energy/ { e = 1; next }
    e && NF >= 2 && $NF ~ /e[-+]/ { v = $NF; sub(/ +[^ ]+$/, ""); gsub(/^ +| +$/, ""); print $0 "|" v; next }
    e { e = 0 }
    /Sub block +2 .*type=float/ { h = 1; next }
    h && NF == 2 && $1 ~ /^[0-9]+$/ { print "dH|" $2; next }
    { h = 0 }
    /step: +1$/ { exit }'; }
echo
printf '%-17s %12s %12s %12s %14s  %s\n' "free energy" "rel dE" "rel ddV/dl" "rel dForeign" "rms rel dF" result
for c in pme rf; do
  d=fep
  pmeflag=(); [[ "$c" == pme ]] && pmeflag=(-pme gpu)
  run "$d/$c-grompp.log" C grompp -f "$d/$c.mdp" -c "$d/conf.gro" -p "$d/topol.top" -o "$d/$c.tpr" -maxwarn 20
  run "$d/$c-s0-cpu.out" M mdrun -s "$d/$c.tpr" -deffnm "$d/$c-s0-cpu" -nsteps 0 -nb gpu ${pmeflag[@]+"${pmeflag[@]}"} -nbfe cpu -notunepme -ntmpi 1 -ntomp "$THREADS"
  run "$d/$c-s0-reprod.out" M mdrun -s "$d/$c.tpr" -deffnm "$d/$c-s0-reprod" -nsteps 0 -nb gpu ${pmeflag[@]+"${pmeflag[@]}"} -nbfe gpu -reprod -notunepme -ntmpi 1 -ntomp "$THREADS"
  for r in 1 2; do
    run "$d/$c-reprod$r.out" M mdrun -s "$d/$c.tpr" -deffnm "$d/$c-reprod$r" -nb gpu ${pmeflag[@]+"${pmeflag[@]}"} -nbfe gpu -reprod -notunepme -ntmpi 1 -ntomp "$THREADS"
  done
  grep -q "Non-bonded free-energy calculations on the GPU" "$d/$c-s0-reprod.log" || { echo "fep $c: free-energy pairs did not run on the GPU with -reprod" >&2; exit 1; }
  edrterms "$d/$c-s0-cpu.edr" > "$d/$c-e-cpu.txt"; edrterms "$d/$c-s0-reprod.edr" > "$d/$c-e-reprod.txt"
  read -r de ddvdl dfor < <(paste -d'|' "$d/$c-e-cpu.txt" "$d/$c-e-reprod.txt" | awk -F'|' '
      function abs(v) { return v < 0 ? -v : v }
      $1 != $3 { bad = 1 }
      $1 == "LJ (SR)" || $1 == "Coulomb (SR)" { a = abs($2-$4)/abs($2); if (a > e) e = a }
      $1 == "dVcoul/dl" || $1 == "dVvdw/dl" { a = abs($2-$4)/abs($2); if (a > l) l = a }
      $1 == "dH" { nh++; a = abs($2-$4); if (a > h) h = a; if (abs($2) > hm) hm = abs($2) }
      END { if (bad || nh == 0) print "mismatch mismatch mismatch"; else printf "%.2e %.2e %.2e\n", e, l, h/hm }')
  forces "$d/$c-s0-cpu.trr" "$d/$c-f-cpu.txt"; forces "$d/$c-s0-reprod.trr" "$d/$c-f-reprod.txt"
  df=$(paste "$d/$c-f-cpu.txt" "$d/$c-f-reprod.txt" | awk '
      { for (i = 1; i <= 3; i++) { x = $i - $(i+3); num += x*x; den += $i*$i } }
      END { if (NR == 0 || den == 0) print "nan"; else printf "%.2e\n", sqrt(num/den) }')
  same=no
  cmp -s "$d/$c-reprod1.edr" "$d/$c-reprod2.edr" && cmp -s "$d/$c-reprod1.trr" "$d/$c-reprod2.trr" && [[ -s "$d/$c-reprod1.trr" ]] && same=yes
  ok=$(awk -v a="$de" -v l="$ddvdl" -v h="$dfor" -v f="$df" -v et="$ETOL" -v bt="$BTOL" -v ft="$FTOL" -v s="$same" \
    'BEGIN { print (a != "mismatch" && a <= et && l <= bt && h <= et && f <= ft && s == "yes") ? "ok" : "FAIL" }')
  [[ "$ok" == ok ]] || FAIL=1
  printf '%-17s %12s %12s %12s %14s  %s (identical %s)\n' "$c -reprod" "$de" "$ddvdl" "$dfor" "$df" "$ok" "$same"
done
exit $FAIL
