#!/usr/bin/env bash
# syn_compare.sh -- synthesise MSA and MAC at identical shapes and census them.
#
# The fairness contract is in mac_tile.sv: same ports, same widths, same adder
# tree, same Q4.12 stage. The MAC is even given 8-bit weight VALUES where MSA
# stores a 5-bit INDEX, i.e. the MAC is given more information per weight.
#
# Predicted multiplier counts:
#   MSA : 2^B * K + M     (candidate bank + one scale mul per output)
#   MAC : M * K  + M      (one mul per weight + one scale mul per output)
# so MSA wins only when M > 2^B, and the win saturates at M/2^B.
#
# Usage: scripts/syn_compare.sh            # default sweep
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUT="results/syn_compare.tsv"
mkdir -p results logs build_syn

printf 'shape\tMSA_mul\tpredicted\tMAC_mul\tpredicted\tMSA_cells\tMAC_cells\tMSA_add\tMAC_add\n' | tee "$OUT"

run() {
  local B=$1 K=$2 M=$3
  local tag="B${B}_K${K}_M${M}"
  local msa_ys="build_syn/msa_${tag}.ys" mac_ys="build_syn/mac_${tag}.ys"

  cat > "$msa_ys" <<EOF
read_verilog -sv -defer ../../NORN_NEXT_COPY/rtl/msa_pkg.sv ../../NORN_NEXT_COPY/rtl/msa_tile.sv
hierarchy -check -top msa_tile -chparam B $B -chparam K $K -chparam M $M
proc
opt -fast
memory
opt -fast
stat
EOF
  cat > "$mac_ys" <<EOF
read_verilog -sv -defer rtl/mac_tile.sv
hierarchy -check -top mac_tile -chparam K $K -chparam M $M
proc
opt -fast
memory
opt -fast
stat
EOF

  nix-shell -p yosys --run "yosys -s $msa_ys" > "logs/msa_${tag}.log" 2>&1
  nix-shell -p yosys --run "yosys -s $mac_ys" > "logs/mac_${tag}.log" 2>&1

  local a b
  a=$(grep -oE '^ +[0-9]+ +\$mul' "logs/msa_${tag}.log" | tail -1 | awk '{print $1}')
  b=$(grep -oE '^ +[0-9]+ +\$mul' "logs/mac_${tag}.log" | tail -1 | awk '{print $1}')
  local ac bc aa ba
  ac=$(grep -oE '^ +[0-9]+ +cells' "logs/msa_${tag}.log" | tail -1 | awk '{print $1}')
  bc=$(grep -oE '^ +[0-9]+ +cells' "logs/mac_${tag}.log" | tail -1 | awk '{print $1}')
  aa=$(grep -oE '^ +[0-9]+ +\$add' "logs/msa_${tag}.log" | tail -1 | awk '{print $1}')
  ba=$(grep -oE '^ +[0-9]+ +\$add' "logs/mac_${tag}.log" | tail -1 | awk '{print $1}')

  local pa=$(( (1 << B) * K + M ))
  local pb=$(( M * K + M ))
  printf 'B=%d K=%d M=%d\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$B" "$K" "$M" "${a:-FAIL}" "$pa" "${b:-FAIL}" "$pb" \
    "${ac:-?}" "${bc:-?}" "${aa:-?}" "${ba:-?}" | tee -a "$OUT"
}

# Sweep M upward at fixed B,K to expose the crossover at M = 2^B.
for M in 8 16 32 64 128; do run 5 8 "$M"; done
# And a wider K to show the bank does not grow with M.
run 5 16 64
run 5 16 128
run 4 16 64

echo
echo "wrote $OUT"
