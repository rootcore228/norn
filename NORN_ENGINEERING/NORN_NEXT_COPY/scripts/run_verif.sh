#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# run_verif.sh -- the verification ladder for the Norn digital datapath.
#
# Every step either passes or fails.  There is no silent skip: a step whose
# tool is missing prints SKIPPED and the script exits non-zero, because "could
# not run" reported as "passed" is exactly the failure recorded as D4 in
# ../../02_CLAIMS.md.
#
# Steps
#   1  reference model self-check                (python, no external tools)
#   2  generate vectors from the model           (python)
#   3  Verilator lint, -Wall, warnings fatal     (verilator)
#   4  simulate msa_tile vs model, bit-exact     (verilator)
#   5  simulate msa_tile_grouped vs model        (verilator)
#   6  Yosys synthesis, latch + multiplier census(yosys)
#   7  SymbiYosys formal, 4 properties           (sby + yices)
#   8  mutation test: prove the suite can fail   (verilator, ~3 min)
#
# Usage
#   scripts/run_verif.sh              # everything
#   scripts/run_verif.sh sim          # steps 1-5
#   scripts/run_verif.sh formal       # step 7 only
#   scripts/run_verif.sh mutation     # step 8 only
#
# Tools come from nix-shell when not on PATH, matching how the rest of the
# project gets ngspice.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PY:-../05_CODE/py}"
OBJ="build/verilator"
OBJ_G="build/verilator_grouped"
VEC="verification/tb/vectors/msa_tile_vectors.txt"
VEC_G="verification/tb/vectors/msa_tile_grouped_vectors.txt"

B=${B:-5}; K=${K:-32}; M=${M:-64}; NG=${NG:-4}

FAILED=0
step() { printf '\n=== %s ===\n' "$*"; }
ok()   { printf 'PASS      %s\n' "$*"; }
bad()  { printf 'FAIL      %s\n' "$*"; FAILED=1; }
skip() { printf 'SKIPPED   %s\n' "$*"; FAILED=1; }
have() { command -v "$1" >/dev/null 2>&1; }

verilator_run() { nix-shell -p verilator --run "$*"; }
yosys_run()     { nix-shell -p yosys --run "$*"; }
sby_run()       { nix-shell -p sby yosys yices --run "$*"; }

WANT="${1:-all}"
mkdir -p build

# ---- 1. reference model ----------------------------------------------------
if [[ "$WANT" == "all" || "$WANT" == "sim" ]]; then
  step "1. reference model self-check"
  if $PY verification/model/msa_ref.py; then ok "reference model properties"; else bad "reference model"; fi

  # ---- 2. vectors ---------------------------------------------------------
  step "2. generate vectors from the reference model"
  mkdir -p "$(dirname "$VEC")"
  if $PY verification/tb/gen_vectors.py --B "$B" --K "$K" --M "$M" --out "$VEC" \
     && $PY verification/tb/gen_vectors_grouped.py --B "$B" --K "$K" --M "$M" --NG "$NG" --out "$VEC_G"; then
    ok "vectors generated"
  else
    bad "vector generation"
  fi

  # ---- 3. lint ------------------------------------------------------------
  step "3. Verilator lint (-Wall, warnings fatal)"
  lint_one() {
    local top=$1; shift
    verilator_run "verilator --lint-only -Wall --top-module $top -Irtl $*" 2>&1 | tee "build/lint_$top.log"
    return ${PIPESTATUS[0]}
  }
  if lint_one msa_tile rtl/msa_pkg.sv rtl/msa_tile.sv \
     && lint_one msa_tile_grouped rtl/msa_pkg.sv rtl/msa_tile_grouped.sv; then
    ok "lint clean (both tiles)"
  else
    bad "lint -- see build/lint_*.log"
  fi

  # ---- 4. msa_tile simulation --------------------------------------------
  step "4. simulate msa_tile vs reference model"
  if verilator_run "verilator --cc --exe --build -O2 -j 4 -Wno-lint \
        --top-module msa_tile -GB=$B -GK=$K -GM=$M -Irtl \
        rtl/msa_pkg.sv rtl/msa_tile.sv verification/tb/tb_msa_tile.cpp \
        --Mdir $OBJ -o tb_msa_tile" >build/verilator_build.log 2>&1; then
    if "$OBJ/tb_msa_tile" "+vec=$VEC"; then ok "msa_tile == model"; else bad "msa_tile vs model"; fi
  else
    bad "Verilator build (msa_tile) -- see build/verilator_build.log"
  fi

  # ---- 5. grouped simulation --------------------------------------------
  step "5. simulate msa_tile_grouped vs reference model"
  if verilator_run "verilator --cc --exe --build -O2 -j 4 -Wno-lint \
        --top-module msa_tile_grouped -GB=$B -GK=$K -GM=$M -GNG=$NG -Irtl \
        rtl/msa_pkg.sv rtl/msa_tile_grouped.sv verification/tb/tb_msa_tile_grouped.cpp \
        --Mdir $OBJ_G -o tb_msa_tile_grouped" >build/verilator_build_grouped.log 2>&1; then
    if "$OBJ_G/tb_msa_tile_grouped" "+vec=$VEC_G"; then ok "grouped tile == model"; else bad "grouped vs model"; fi
  else
    bad "Verilator build (grouped) -- see build/verilator_build_grouped.log"
  fi
fi

# ---- 6. synthesis ---------------------------------------------------------
if [[ "$WANT" == "all" || "$WANT" == "synth" ]]; then
  step "6. Yosys synthesis census (small shape -- see scripts/measure_area.sh)"
  cat > build/_syn_gate.ys <<'EOF'
read_verilog -sv -defer rtl/msa_pkg.sv rtl/msa_tile.sv
hierarchy -check -top msa_tile -chparam M 16 -chparam K 8 -chparam B 4
proc
opt
memory
opt
stat
EOF
  if yosys_run "yosys -s build/_syn_gate.ys" >build/yosys_synth.log 2>&1; then
    ok "synthesizes"
    # Predicted multiplier count for M=16 K=8 B=4: 2**4*8 + 16 = 144.
    NMUL=$(grep -oE '^\s+[0-9]+\s+\$mul' build/yosys_synth.log | awk '{print $1}' | head -1)
    if [[ "${NMUL:-0}" == "144" ]]; then
      ok "multiplier count 144 == 2**B*K + M (architecture confirmed)"
    else
      bad "multiplier count ${NMUL:-0}, expected 144 -- architecture claim broken"
    fi
    if grep -qiE '(^|[^o]) latch inferred|inferred .*latch' build/yosys_synth.log \
       || [[ $(grep -c '\$dlatch' build/yosys_synth.log) != "0" ]]; then
      bad "latches inferred -- see build/yosys_synth.log"
    else
      ok "no latches inferred (\$dlatch count 0)"
    fi
  else
    bad "Yosys -- see build/yosys_synth.log"
  fi
fi

# ---- 7. formal ------------------------------------------------------------
if [[ "$WANT" == "all" || "$WANT" == "formal" ]]; then
  step "7. SymbiYosys formal (P1-P4, bounded depth 14)"
  if sby_run "sby -f verification/formal/msa_props.sby" >build/formal.log 2>&1; then
    ok "P1-P4 proven (bounded)"
  else
    bad "formal -- see build/formal.log"
    grep -E "failed assertion" build/formal.log | head -3
  fi
fi

# ---- 8. mutation ----------------------------------------------------------
# This step exists because a passing test suite proves nothing until it has been
# shown that it can fail.  Each mutation is a plausible real bug, and the suite
# must reject every one.
if [[ "$WANT" == "all" || "$WANT" == "mutation" ]]; then
  step "8. mutation test -- the suite must reject known-bad RTL"
  GOOD="build/_msa_tile_good.sv"
  cp rtl/msa_tile.sv "$GOOD"
  mut_fail=0
  mutate() {
    local name=$1 sedexpr=$2
    sed "$sedexpr" "$GOOD" > rtl/msa_tile.sv
    if verilator_run "verilator --cc --exe --build -O2 -j 4 -Wno-lint \
          --top-module msa_tile -GB=$B -GK=$K -GM=$M -Irtl \
          rtl/msa_pkg.sv rtl/msa_tile.sv verification/tb/tb_msa_tile.cpp \
          --Mdir build/mut -o tb" >/dev/null 2>&1; then
      if ./build/mut/tb "+vec=$VEC" >/dev/null 2>&1; then
        printf 'NOT CAUGHT  %s\n' "$name"; mut_fail=1
      else
        printf 'caught      %s\n' "$name"
      fi
    else
      printf 'caught(build) %s\n' "$name"
    fi
    cp "$GOOD" rtl/msa_tile.sv
  }
  mutate "rounding constant"      "s/RND_POS = 2048/RND_POS = 2047/"
  mutate "sign extension removed" "s/{{(ACC_W-(ACT_W+LVL_W)){sel\\[ki\\]\\[ACT_W+LVL_W-1\\]}},/{{(ACC_W-(ACT_W+LVL_W)){1'b0}},/"
  mutate "adder leaf dropped"     "s/assign tree\\[ni\\] = tree\\[2\\*ni\\] + tree\\[2\\*ni+1\\];/assign tree[ni] = tree[2*ni];/"
  if [[ $mut_fail -eq 0 ]]; then ok "all mutations caught"; else bad "a mutation survived the suite"; fi
fi

printf '\n'
if [[ $FAILED -eq 0 ]]; then printf 'ALL STEPS PASSED\n'; exit 0; fi
printf 'AT LEAST ONE STEP FAILED\n'; exit 1
