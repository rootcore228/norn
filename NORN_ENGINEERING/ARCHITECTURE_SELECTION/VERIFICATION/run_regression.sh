#!/usr/bin/env bash
# run_regression.sh -- one regression binary per documented bug.
#
# B1 needs msa_tile_grouped (K=31, NG=2, ACC_W=20).
# B3/B4 need msa_tile      (K=31, ACC_W=20).
#
# Both use the CANONICAL RTL in RTL/MSA/. If a fix is reverted, the matching
# block fails. Verified by mutation in the log.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p build LOGS
FAILED=0

echo "=== B1: grouped overflow propagation ==="
rm -rf build/b1
nix-shell -p verilator --run "verilator --cc --exe --build -O2 -j 4 -Wno-lint \
  --top-module msa_tile_grouped -GB=5 -GK=31 -GM=32 -GNG=2 -GACC_W=20 \
  -IRTL/MSA RTL/MSA/msa_pkg.sv RTL/MSA/msa_tile_grouped.sv \
  VERIFICATION/tb_b1_grouped.cpp --Mdir build/b1 -o tb" \
  > LOGS/reg_b1_build.log 2>&1
if ./build/b1/tb 2>&1 | tee LOGS/reg_b1.log | tail -4; then :; else FAILED=1; fi

echo
echo "=== B3 + B4: saturation reachable, reset clears codebook ==="
rm -rf build/b34
nix-shell -p verilator --run "verilator --cc --exe --build -O2 -j 4 -Wno-lint \
  --top-module msa_tile -GB=5 -GK=31 -GM=32 -GACC_W=20 \
  -IRTL/MSA RTL/MSA/msa_pkg.sv RTL/MSA/msa_tile.sv \
  VERIFICATION/tb_b34_tile.cpp --Mdir build/b34 -o tb" \
  > LOGS/reg_b34_build.log 2>&1
if ./build/b34/tb 2>&1 | tee LOGS/reg_b34.log | tail -6; then :; else FAILED=1; fi

echo
if [[ $FAILED -eq 0 ]]; then echo "REGRESSION: PASS"; else echo "REGRESSION: FAIL"; fi
exit $FAILED
