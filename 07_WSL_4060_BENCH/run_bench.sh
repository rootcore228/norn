#!/usr/bin/env bash
# NORN GPU bench — one command on this laptop (NixOS + RTX 5060 Laptop).
#
#   ./run_bench.sh                 # probe + energy + sweep, then summarise
#   ./run_bench.sh energy          # only the power measurement
#   ./run_bench.sh sweep           # only the codec sweep (5-bit preset)
#   ./run_bench.sh scaling         # 4/5/8-bit ladder for model-size comparison
#   ./run_bench.sh probe           # is power readable? runs nothing else
#   ./run_bench.sh setup           # install/refresh the environment only
#
# Environment overrides (all optional):
#   MODEL=Qwen/Qwen2.5-1.5B        model for the energy measurement
#   SWEEP_MODEL=Qwen/Qwen2.5-1.5B  model for the sweep
#   DTYPE=auto|fp32|fp16|bf16      default auto: fp32 if it fits, else fp16
#   PRESET=fives|scaling           default fives
#   VENV=/path                     default ./.venv next to this script
#   ALLOW_BATTERY=1                run on battery anyway (recorded)
#   CORPUS=/path/wikitext2_test.txt
#
# What it refuses to do, on purpose:
#   * It will not run without a visible NVIDIA GPU. Both artefacts claim to
#     describe a GPU; producing them on a CPU and shipping them would be a
#     fabricated measurement.
#   * It will not replace a working CUDA torch build with a CPU wheel.
#   * It will not invent a power number. If the sensor is unreadable, the energy
#     artefact is simply not written and `all` exits 2.
#   * It will not run the energy benchmark on battery without being told: on
#     battery the GPU power cap is usually cut, which changes J/token.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

VENV="${VENV:-$HERE/.venv}"
PY="$VENV/bin/python"
KIND="${1:-all}"
DTYPE="${DTYPE:-auto}"
PRESET="${PRESET:-fives}"
MODEL="${MODEL:-Qwen/Qwen2.5-0.5B}"
SWEEP_MODEL="${SWEEP_MODEL:-$MODEL}"

say()  { printf '\n\033[1m=== %s\033[0m\n' "$*"; }
warn() { printf '\033[33m!!  %s\033[0m\n' "$*" >&2; }
die()  { printf '\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

# --------------------------------------------------------------------------- #
# 0. Host: what OS, what GPU, is there a power sensor, is it on battery
# --------------------------------------------------------------------------- #
say "host"
python3 - <<'EOF'
import sys
sys.path.insert(0, ".")
import bench_env
print(f"os:   {bench_env.os_label()}")
print(f"wsl:  {bench_env.is_wsl()}   nixos: {bench_env.is_nixos()}")
dirs = bench_env.nixos_loader_dirs()
print(f"nixos loader dirs: {dirs if dirs else '(none needed)'}")
EOF

if ! command -v python3 >/dev/null 2>&1; then
  die "python3 not found. On NixOS: nix-shell -p python3"
fi

# nvidia-smi is off PATH on NixOS. Ask bench_env where it is.
SMI="$(python3 - <<'EOF'
import sys
sys.path.insert(0, ".")
import bench_env
print(bench_env.find_nvidia_smi() or "")
EOF
)"
if [ -z "$SMI" ]; then
  warn "nvidia-smi not found."
  python3 -c 'import sys; sys.path.insert(0,"."); import bench_env; print(bench_env.driver_hint())'
  die "no NVIDIA driver visible"
fi
echo "nvidia-smi: $SMI"

python3 - "$SMI" <<'EOF'
import json, sys
sys.path.insert(0, ".")
import bench_env
inv = bench_env.gpu_inventory()
print(f"gpu:    {inv.get('name')}")
print(f"driver: {inv.get('driver_version')}")
print(f"vram:   {inv.get('vram_gib')} GiB")
print(f"power:  draw={inv.get('power_draw_w')} W  cap={inv.get('power_limit_w')} W "
      f"(min {inv.get('power_min_limit_w')}, max {inv.get('power_max_limit_w')})")
print(f"laptop: {inv.get('looks_laptop')}")
bat = bench_env.battery_state()
if bat:
    print(f"battery: on_ac={bat.get('on_ac')} "
          f"{[(b['name'], b['status'], b['capacity_percent']) for b in bat['batteries']]}")
else:
    print("battery: none (desktop)")
if not inv.get("power_readable"):
    print("power.draw is NOT readable -> the energy artefact cannot be produced")
EOF

# --------------------------------------------------------------------------- #
# 1. Python environment (uv, NixOS loader path, CUDA torch)
# --------------------------------------------------------------------------- #
say "python environment ($VENV)"

# NixOS: manylinux wheels cannot find libstdc++/libgcc_s without this.
LD_PREFIX="$(python3 - <<'EOF'
import sys
sys.path.insert(0, ".")
import bench_env
print(bench_env.loader_path_env())
EOF
)"
if [ -n "$LD_PREFIX" ]; then
  export LD_LIBRARY_PATH="$LD_PREFIX"
  echo "LD_LIBRARY_PATH prefix set from the compiler: $LD_PREFIX"
fi

if [ ! -x "$PY" ]; then
  if command -v uv >/dev/null 2>&1; then
    echo "creating $VENV with uv"
    uv venv --python 3.13 "$VENV"
  else
    echo "creating $VENV with python3 -m venv (uv not found; slower)"
    python3 -m venv "$VENV"
  fi
fi

# uv needs the target interpreter selected by ENVIRONMENT VARIABLE, not by a
# `--python` flag before the subcommand. `uv pip --python <py> install ...` is
# parsed as `uv pip` with an unknown argument and prints `Usage: uv pip` while
# exiting non-zero -- which, on the first run, looked like every PyTorch index
# had failed. Confirmed on uv 0.11 and 0.13.
PIP=("$PY" -m pip)
USE_UV=1
if [ "${NORN_NO_UV:-0}" = "1" ]; then USE_UV=0; fi
if ! command -v uv >/dev/null 2>&1; then USE_UV=0; fi
if [ "$USE_UV" = "1" ]; then
  export UV_PYTHON="$VENV"
  # A 800 MiB CUDA wheel on a slow link takes longer than uv's 30 s default and
  # survives more than 3 retries' worth of flakiness. Both are raised instead of
  # letting a network hiccup look like an incompatible index.
  export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-180}"
  export UV_RETRIES="${UV_RETRIES:-10}"
  PIP=(uv pip)
fi
"${PIP[@]}" install --upgrade pip wheel >/dev/null 2>&1 || true

torch_ok() {
  "$PY" - <<'EOF' >/dev/null 2>&1
import torch
assert torch.cuda.is_available()
EOF
}

if torch_ok; then
  echo "torch already present with CUDA: $("$PY" -c 'import torch; print(torch.__version__, torch.version.cuda)')"
else
  say "installing the CUDA torch wheel"
  # Blackwell (RTX 50-series, sm_120) needs a recent wheel. Try newest first and
  # fall back, instead of parsing the driver string and guessing.
  installed=0
  for idx in cu130 cu128 cu126 cu124; do
    echo "  trying $idx ..."
    if "${PIP[@]}" install "torch>=2.6" --index-url "https://download.pytorch.org/whl/$idx" >/tmp/norn_torch_install.log 2>&1; then
      if torch_ok; then installed=1; break; fi
    fi
    tail -3 /tmp/norn_torch_install.log | sed 's/^/    /' || true
  done
  [ "$installed" = "1" ] || die "could not install a CUDA torch build that launches a kernel. See /tmp/norn_torch_install.log"
fi

say "installing requirements"
if [ "$USE_UV" = "1" ]; then
  uv pip install -r requirements.txt
else
  "$PY" -m pip install -r requirements.txt
fi

say "GPU toolchain probe (real matmul, not just is_available)"
PROBE_JSON="$(python3 - "$PY" <<'EOF'
import sys
sys.path.insert(0, ".")
import bench_env
print(bench_env.PYTORCH_PROBE)
EOF
)"
PROBE_OUT="$("$PY" -c "$PROBE_JSON" 2>&1 || true)"
echo "$PROBE_OUT"
case "$PROBE_OUT" in
  *'"matmul_ok": true'*) ;;
  *) die "torch sees no working CUDA matmul. A wheel without this GPU's sm_ arch enumerates the device and then fails at the first kernel.
$(echo "$PROBE_OUT" | tail -5)" ;;
esac

if [ "$KIND" = "setup" ]; then say "setup complete"; exit 0; fi

# --------------------------------------------------------------------------- #
# 2. Benchmarks
# --------------------------------------------------------------------------- #
# Written as `if` blocks, not `[ ... ] && ...`: under `set -e` an AND-list whose
# test fails returns 1, and relying on bash's exception for && lists is a trap
# for whoever edits this next.
DTYPE_ARGS=()
if [ "$DTYPE" != "auto" ]; then DTYPE_ARGS=(--dtype "$DTYPE"); fi
BATTERY_ARGS=()
if [ "${ALLOW_BATTERY:-0}" = "1" ]; then BATTERY_ARGS=(--no-battery-check); fi

POWER_OK=0
probe_power() {
  if "$PY" measure_gpu_energy.py --probe-only --backend "${POWER_BACKEND:-auto}"; then
    POWER_OK=1
    echo "power: readable"
    return 0
  fi
  echo "power: NOT readable on this machine. The energy artefact cannot be"
  echo "       measured, and nothing will be written in its place."
  return 1
}

if [ "$KIND" = "probe" ]; then
  say "probe: can power actually be read?"
  probe_power || exit 1
  exit 0
fi

if [ "$KIND" = "all" ] || [ "$KIND" = "energy" ]; then
  say "probe: can power actually be read?"
  if probe_power; then
    say "energy: $MODEL, 512 tokens, 5 runs, dtype=$DTYPE"
    "$PY" measure_gpu_energy.py \
        --model "$MODEL" --tokens 512 --runs 5 \
        "${DTYPE_ARGS[@]}" "${BATTERY_ARGS[@]}" \
        --backend "${POWER_BACKEND:-auto}" || POWER_OK=0
  else
    if [ "$KIND" = "energy" ]; then
      die "asked for energy only, and power is unreadable. Nothing to do."
    fi
    warn "continuing with the codec sweep, which does not need the sensor"
  fi
fi

if [ "$KIND" = "all" ] || [ "$KIND" = "sweep" ] || [ "$KIND" = "scaling" ]; then
  # `set -e` is not on for this construct by accident: a failing `[ ] &&` as the
  # last command of a function would return 1 and abort the script, so it is
  # written as a full if.
  if [ "$KIND" = "scaling" ]; then PRESET="scaling"; fi

  say "codec self-test (no model, ~10 s)"
  "$PY" sweep_5bit_optimal.py --self-test

  # WikiText-2: prefer a local copy, since the folder is meant to be copied away
  # from the repository.
  CORPUS_PATH="${CORPUS:-}"
  if [ -z "$CORPUS_PATH" ]; then
    for candidate in "$HERE/wikitext2_test.txt" \
                     "$HERE/../05_CODE/phase4/data/wikitext2_test.txt"; do
      if [ -f "$candidate" ]; then CORPUS_PATH="$candidate"; break; fi
    done
  fi
  if [ -n "$CORPUS_PATH" ]; then
    echo "corpus: $CORPUS_PATH"
    CORPUS_ARGS=(--corpus "$CORPUS_PATH")
  else
    echo "corpus: none found locally; the sweep will download wikitext-2-raw-v1"
    CORPUS_ARGS=()
  fi

  if [ "$PRESET" = "scaling" ]; then
    say "scaling ladder: INT8 / INT4 g128 / INT4 asym g32 / INT5 g32 on $SWEEP_MODEL"
  else
    say "5-bit sweep: 7 formats x 2 regions x 20 windows on $SWEEP_MODEL"
  fi
  "$PY" sweep_5bit_optimal.py \
      --preset "$PRESET" \
      --model "$SWEEP_MODEL" \
      --dtype "$DTYPE" \
      --n-boot "${N_BOOT:-4000}" \
      "${CORPUS_ARGS[@]}"
fi

# --------------------------------------------------------------------------- #
# 3. Summary — what actually landed, and what is missing
# --------------------------------------------------------------------------- #
say "artefacts"
shopt -s nullglob
found=0
for f in gpu_energy_*.json sweep_*.json; do
  [ -e "$f" ] || continue
  found=1
  python3 - "$f" <<'EOF'
import json, sys
path = sys.argv[1]
try:
    d = json.load(open(path))
except Exception as exc:
    print(f"  {path}: unreadable ({exc})")
    sys.exit(0)
prov = d.get("provenance")
if prov == "MEASURED":
    agg = d.get("aggregate", {})
    j = agg.get("j_per_token_total", {})
    print(f"  {path}")
    print(f"    MEASURED  {d.get('device', {}).get('name')}")
    print(f"    J/token = {j.get('mean')} CI95 {j.get('ci95')}")
    print(f"    cap = {d.get('device', {}).get('power_limit_w')} W")
else:
    rows = d.get("rows", [])
    print(f"  {path}")
    print(f"    {prov}  {d.get('config', {}).get('model')} "
          f"({d.get('config', {}).get('dtype')})")
    for r in rows:
        print(f"      {r['format']:22s} {r['bits_per_weight']:6.4f} b/w  "
              f"{r['region']} ratio {r['ppl_ratio']:.4f} "
              f"CI [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]")
EOF
done
if [ "$found" = "0" ]; then
  warn "no artefacts written"
fi

# A run that produced the sweep but not the energy is a partial success: say so
# loudly and exit non-zero, so "the script finished" is never read as "both
# artefacts exist".
if [ "$KIND" = "all" ] && [ "$POWER_OK" -ne 1 ]; then
  printf '\n\033[33m!!  the codec sweep finished, the energy artefact was NOT produced.\033[0m\n' >&2
  printf '    Do not report a power number from this run.\n' >&2
  exit 2
fi
