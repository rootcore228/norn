#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# measure_area.sh -- synthesis census of the MSA datapath as a function of
# shape, so the "M/2**B multiplier reduction" claim is measured rather than
# asserted.
#
# Why this exists
# ===============
# The whole architecture rests on one inequality:
#     multipliers(MSA) = 2**B * K  +  M        (bank + scale)
#     multipliers(MAC) = M * K
# so the win is M / 2**B, which is only real when M >> 2**B.  A design that
# gets this wrong still simulates correctly and still passes the accuracy
# tests, so the only way to catch it is to count cells after synthesis.
#
# This script prints, for each (B,K,M) shape:
#     predicted multipliers   (from the formula above)
#     observed  $mul cells    (from Yosys, after techmap)
#     generic gate count      (Yosys $_-cells, not a real standard-cell count)
#     inferred latches        (must be zero)
#
# IMPORTANT: the gate count is Yosys generic gates, NOT a standard-cell area
# and NOT an FPGA LUT count.  It is comparable only to another run of this
# script at the same technology mapping.  Any mm^2 number derived from it would
# be fiction until a real synthesis/PDK run exists (see PERFORMANCE_MODEL.md
# section 9 for what is and is not claimed).
#
# Usage
#   scripts/measure_area.sh                       # default sweep
#   scripts/measure_area.sh "5 32 64"             # one shape: B K M
#
# Output: build/area_study.tsv and stdout.

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p build
OUT="build/area_study.tsv"

run_shape() {
  local B=$1 K=$2 M=$3
  local NL=$((1 << B))
  local pred=$((NL * K + M))
  local ys="build/_syn_${B}_${K}_${M}.ys"
  cat > "$ys" <<EOF
read_verilog -sv -defer rtl/msa_pkg.sv rtl/msa_tile.sv
hierarchy -check -top msa_tile -chparam M $M -chparam K $K -chparam B $B
proc
opt
memory
opt
stat
EOF
  # -defer is essential: without it read_verilog elaborates at the module's
  # default M=64/K=32 shape first and can exhaust memory before chparam runs.
  local log="build/_syn_${B}_${K}_${M}.log"
  if ! nix-shell -p yosys --run "yosys -s $ys" >"$log" 2>&1; then
    printf '%s\t%s\t%s\t%s\tFAILED\t-\t-\n' "$B" "$K" "$M" "$pred"
    return
  fi
  local mul add dlatch cells
  mul=$(grep -oE '^\s+[0-9]+\s+\$mul' "$log" | awk '{print $1}' | head -1)
  add=$(grep -oE '^\s+[0-9]+\s+\$add' "$log" | awk '{print $1}' | head -1)
  dlatch=$(grep -oE '^\s+[0-9]+\s+\$dlatch' "$log" | awk '{print $1}' | head -1)
  cells=$(grep -oE '^[[:space:]]+[0-9]+[[:space:]]+cells' "$log" | awk '{print $1}' | head -1)
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$B" "$K" "$M" "$pred" "${mul:-0}" "${add:-0}" "${dlatch:-0}"
}

printf 'B\tK\tM\tpredicted_mul\tobserved_mul\tadd_cells\tdlatch\n' | tee "$OUT"

if [[ $# -eq 1 ]]; then
  read -r B K M <<<"$1"
  run_shape "$B" "$K" "$M" | tee -a "$OUT"
else
  # A sweep that isolates each axis: B (codebook), K (reduction), M (channels).
  # M is the axis that must grow for the architecture to pay, so it gets the
  # widest range.  Shapes stay small enough for Yosys generic synthesis; a
  # 64x32 tile is a 200k-cell design and is measured on FPGA, not here.
  for B in 3 4 5; do
    for K in 8 16; do
      for M in 16 32; do
        run_shape "$B" "$K" "$M" | tee -a "$OUT"
      done
    done
  done
fi

printf '\nwrote %s\n' "$OUT"
printf 'Predicted vs observed multipliers: equal means the datapath has exactly\n'
printf 'the multiplier count the architecture claims. A gap means the tool\n'
printf 'inferred extra arithmetic (or the formula is wrong).\n'
