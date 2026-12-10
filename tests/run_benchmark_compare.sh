#!/usr/bin/env bash
# Batch benchmark: EBE-PCG vs SparseGenGpu-PCG vs UmfPack, GPU & CPU, at 5w/20w/50w DOF.
# Each (solver, backend) runs the SAME brick model; UmfPack is the correctness
# reference. Results are appended to benchmark_results.txt (TSV).

set -u
cd "$(dirname "$0")/.."
EXE=./build-mingw/OpenSees.exe
SCRIPT=tests/benchmark_compare.tcl
TOL=1.0e-10
OUT=benchmark_results.txt

# scale name -> nx ny nz
declare -a NAMES=(5w 20w 50w)
declare -a NX=(25 40 54)
declare -a NY=(25 40 54)
declare -a NZ=(25 40 54)

echo "==========================================================" | tee -a "$OUT"
echo "benchmark run @ $(date '+%F %T')  (tol=$TOL)" | tee -a "$OUT"
echo "solver	backend	scale	dof	ele	ok	time_ms	disp" | tee -a "$OUT"

run_one () {
    local solver="$1" backend="$2" nx="$3" ny="$4" nz="$5" label="$6"
    local env=""
    if [ "$backend" = "CPU" ]; then
        if [ "$solver" = "ebepcg" ]; then env="OPENSEES_EBE_CUDA=0"; fi
        if [ "$solver" = "sparsegpucg" ]; then env="OPENSEES_SPARSEGPU_CUDA=0"; fi
    fi
    local line
    line=$(env $env "$EXE" "$SCRIPT" "$solver" "$nx" "$ny" "$nz" "$TOL" 2>&1 | grep '^RESULT')
    # parse RESULT solver=... dof=... ele=... ok=... time_ms=... disp=...
    local dof ele ok time_ms disp
    dof=$(echo "$line"   | sed -n 's/.*dof=\([0-9]*\).*/\1/p')
    ele=$(echo "$line"   | sed -n 's/.*ele=\([0-9]*\).*/\1/p')
    ok=$(echo "$line"    | sed -n 's/.*ok=\([-0-9]*\).*/\1/p')
    time_ms=$(echo "$line"| sed -n 's/.*time_ms=\([0-9]*\).*/\1/p')
    disp=$(echo "$line"  | sed -n 's/.*disp=[[:space:]]*\([-0-9.eE+]*\).*/\1/p')
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$solver" "$backend" "$label" "$dof" "$ele" "$ok" "$time_ms" "$disp" | tee -a "$OUT"
}

for i in 0 1 2; do
    label=${NAMES[$i]}; nx=${NX[$i]}; ny=${NY[$i]}; nz=${NZ[$i]}
    # UmfPack reference (direct solver) - correctness baseline, CPU only
    run_one UmfPack     REF   "$nx" "$ny" "$nz" "$label"
    # EBE-PCG
    run_one ebepcg      GPU   "$nx" "$ny" "$nz" "$label"
    run_one ebepcg      CPU   "$nx" "$ny" "$nz" "$label"
    # SparseGenGpu-PCG
    run_one sparsegpucg GPU   "$nx" "$ny" "$nz" "$label"
    run_one sparsegpucg CPU   "$nx" "$ny" "$nz" "$label"
done

echo "done @ $(date '+%F %T')" | tee -a "$OUT"
