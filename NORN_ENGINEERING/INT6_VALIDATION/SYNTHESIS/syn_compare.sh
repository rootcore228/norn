#!/usr/bin/env bash
# Compare INT4/5/6/8 MAC tiles at identical M, K, ACT_W, ACC_W, architecture.
# The ONLY variable is the weight width. Honest comparison: same function,
# same pipeline (none), same output contract.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p LOGS RESULTS
OUT=RESULTS/synthesis_compare.tsv
printf 'W_W\tbits_per_weight\tmul\tadd\tdff\tmux\tcells\n' | tee "$OUT"
for w in 4 5 6 8; do
  cat > /tmp/syn_w$w.ys <<Y
read_verilog -sv -defer $(pwd)/RTL/int6_mac_tile.sv
hierarchy -check -top int6_mac_tile -chparam M 32 -chparam K 8 -chparam W_W $w
proc
opt -fast
memory
opt -fast
stat
Y
  log=LOGS/syn_w$w.log
  timeout 900 nix-shell -p yosys --run "yosys -s /tmp/syn_w$w.ys" > "$log" 2>&1
  g() { grep -oE "^ +[0-9]+ +\\\$$1" "$log" | tail -1 | awk '{print $1}'; }
  c=$(grep -oE "^ +[0-9]+ +cells" "$log" | tail -1 | awk '{print $1}')
  bw=$(awk -v w=$w 'BEGIN{printf "%.2f", w + 16.0/64}')
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$w" "$bw" "$(g mul)" "$(g add)" "$(g dff)" "$(g mux)" "${c:-?}" | tee -a "$OUT"
done
