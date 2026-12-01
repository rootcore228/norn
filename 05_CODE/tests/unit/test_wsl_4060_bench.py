"""Tests for the autonomous RTX-4060 benchmark folder (`07_WSL_4060_BENCH/`).

Two things need pinning here, and neither can be pinned by running the scripts
(local machine: no CUDA, and a full sweep needs a model run and a GPU).

1. **The measurement maths.** The energy artefact is the first `MEASURED` number
   in the project. If trapezoid integration, the t-interval, or the sample-period
   health check is wrong, the artefact is wrong and nothing downstream can tell.
   So the integration is tested directly on synthetic traces where the area is
   known by hand.
2. **The codec bit budget.** The sweep claims specific bits/weight for specific
   formats. Those numbers are the entire point of the sweep, so the packing is
   round-tripped and the rates are recomputed from the packed byte length.

The scripts are standalone by design (they must run on a machine that has only
this folder), so they are imported by path rather than installed.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[3] / "07_WSL_4060_BENCH"
if not BENCH.is_dir():  # pragma: no cover - the folder is part of the package
    pytest.skip(f"{BENCH} missing", allow_module_level=True)
sys.path.insert(0, str(BENCH))

import measure_gpu_energy as energy  # noqa: E402
import sweep_5bit_optimal as sweep  # noqa: E402


# --------------------------------------------------------------------------- #
# Folder contract
# --------------------------------------------------------------------------- #
def test_folder_is_self_contained():
    """Four deliverables plus the launcher; nothing may be imported from the repo.

    `README_WSL.md` promises the folder can be copied alone. A single
    `from norn...` import would silently break that promise, so scan for it.
    """
    for name in ("requirements.txt", "run_bench.sh", "README_WSL.md",
                 "measure_gpu_energy.py", "sweep_5bit_optimal.py",
                 "bench_env.py"):
        assert (BENCH / name).is_file(), f"{name} missing"
    for name in ("measure_gpu_energy.py", "sweep_5bit_optimal.py",
                 "bench_env.py"):
        src = (BENCH / name).read_text()
        for forbidden in ("import norn", "from norn", "import simulator",
                          "from simulator", "from phase4", "import phase4"):
            assert forbidden not in src, f"{name} depends on the repo: {forbidden}"


def test_launcher_is_strict_and_checks_the_gpu():
    src = (BENCH / "run_bench.sh").read_text()
    assert "set -euo pipefail" in src
    assert "nvidia-smi" in src
    assert "power.draw" in src, "must warn when the power sensor is missing"
    for mode in ("all", "energy", "sweep", "probe", "setup", "scaling"):
        assert mode in src


def test_launcher_handles_the_nixos_loader_problem():
    """NixOS has no /usr/lib, so a manylinux numpy/torch wheel cannot import.

    Verified on the retargeted machine: `import numpy` fails with
    `libstdc++.so.6: cannot open shared object file` unless the C++ runtime from
    the Nix store is on LD_LIBRARY_PATH. The launcher must set it before any
    Python that imports numpy, and it must derive the path from the compiler
    rather than hard-coding a store hash that changes on every update.
    """
    src = (BENCH / "run_bench.sh").read_text()
    assert "LD_LIBRARY_PATH" in src
    assert "bench_env.loader_path_env" in src
    assert "print-file-name" in (BENCH / "bench_env.py").read_text()


def test_launcher_checks_a_real_cuda_matmul_not_just_is_available():
    """`torch.cuda.is_available()` is True on a Blackwell card even with a wheel
    that lacks sm_120; the failure appears at the first kernel launch. The
    launcher must run a matmul before claiming the toolchain works."""
    src = (BENCH / "run_bench.sh").read_text()
    assert "torch_ok" in src
    assert "matmul_ok" in src
    probe = (BENCH / "bench_env.py").read_text()
    assert "torch.randn" in probe and "matmul_ok" in probe


def _fake_host(tmp_path: Path, *, probe_ok: bool) -> tuple[Path, Path]:
    """A throwaway WSL host: stub `nvidia-smi` and stub venv python.

    The launcher's whole value is its control flow, and the failure it got wrong
    is a control-flow failure (energy aborting the sweep), so it is tested by
    running it rather than by grepping it. `probe_ok` decides whether the stub
    python answers the power probe successfully.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # nvidia-smi: the launcher only parses the CSV columns it asks for.
    (bin_dir / "nvidia-smi").write_text(f"""#!/usr/bin/env bash
case "$*" in
  *--query-gpu=name,driver_version,power.draw,power.limit*)
    echo "NVIDIA GeForce RTX 4060, 610.88, 52, 115.00";;
  *--query-gpu=name*) echo "NVIDIA GeForce RTX 4060";;
  *--query-gpu=driver_version*) echo "610.88";;
  *--query-gpu=power.draw*) echo "52";;
  *) echo "NVIDIA GeForce RTX 4060, 610.88, 52, 115.00";;
esac
""")
    (bin_dir / "nvidia-smi").chmod(0o755)

    venv_py = tmp_path / "venv" / "bin" / "python"
    venv_py.parent.mkdir(parents=True)
    probe_rc = 0 if probe_ok else 1
    venv_py.write_text(f"""#!/usr/bin/env bash
# Record what the launcher asked for, then answer like a real interpreter.
echo "$@" >> "{tmp_path}/calls.log"
for a in "$@"; do
  case "$a" in
    --probe-only) exit {probe_rc};;
    --self-test) exit 0;;
  esac
done
if [ "$1" = "-" ]; then
  cat >/dev/null
  exit 0
fi
if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then exit 0; fi
if [ "$1" = "-c" ]; then
  # The launcher runs a real matmul probe (bench_env.PYTORCH_PROBE). Order
  # matters: that probe mentions torch.cuda.is_available() too, so the matmul
  # pattern must be tested first or the stub answers like the health check and
  # prints nothing.
  case "$*" in
    *torch.randn*)
      echo '{{"torch": "2.9.0+cu130", "cuda_available": true, "matmul_ok": true, "capability": "12.0"}}';;
    *"torch.cuda.is_available"*) exit 0;;
    *"import torch"*print*) echo "2.9.0+cu130 13.0";;
    *) exit 0;;
  esac
  exit 0
fi
# sweep_5bit_optimal.py --out ... -> pretend to write the artefact.
for a in "$@"; do
  case "$a" in
    sweep_5bit_optimal.py) echo '{{"provenance": "SIMULATED", "rows": []}}' > sweep_5bit_optimal.json; exit 0;;
    measure_gpu_energy.py) exit 0;;
  esac
done
exit 0
""")
    venv_py.chmod(0o755)

    work = tmp_path / "bench"
    work.mkdir()
    for name in ("run_bench.sh", "requirements.txt",
                 "measure_gpu_energy.py", "sweep_5bit_optimal.py",
                 "bench_env.py"):
        shutil.copy2(BENCH / name, work / name)
    for name in ("bench_env.py",):
        shutil.copy2(BENCH / name, work / name)
    return work, bin_dir


def test_probe_mode_reports_unreadable_power_without_running_anything(tmp_path):
    """`probe` exists so a user can find out in seconds, not after a download."""
    work, bin_dir = _fake_host(tmp_path, probe_ok=False)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}",
           "VENV": str(tmp_path / "venv"), "NORN_NO_UV": "1"}
    out = subprocess.run(["bash", str(work / "run_bench.sh"), "probe"],
                         cwd=work, env=env, capture_output=True, text=True)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "NOT readable" in out.stdout
    calls = (tmp_path / "calls.log").read_text()
    assert "--probe-only" in calls
    assert "sweep_5bit_optimal.py" not in calls, (
        "probe must not start the sweep")
    assert not list(work.glob("sweep_*.json"))


def test_unreadable_power_does_not_abort_the_sweep_in_all_mode(tmp_path):
    """The bug this fixes: `all` used to die before the sweep ever started.

    On RTX 4060 + WSL2 + driver 610.88 power.draw is [N/A], so the energy half is
    unavailable while the codec sweep works fine. Aborting `all` there throws away
    the half that works; silently exiting 0 would let a missing measurement pass
    for success. So: run the sweep, then exit 2.
    """
    work, bin_dir = _fake_host(tmp_path, probe_ok=False)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}",
           "VENV": str(tmp_path / "venv"), "NORN_NO_UV": "1"}
    out = subprocess.run(["bash", str(work / "run_bench.sh"), "all"],
                         cwd=work, env=env, capture_output=True, text=True)
    calls = (tmp_path / "calls.log").read_text()
    assert "sweep_5bit_optimal.py" in calls, (
        "the sweep must run even when the power sensor is dead")
    assert list(work.glob("sweep_*.json"))
    assert out.returncode == 2, out.stdout + out.stderr
    assert "energy artefact was NOT produced" in out.stderr
    assert not list(work.glob("gpu_energy_*.json")), (
        "no energy artefact may be written when power is unreadable")


def test_energy_only_mode_still_fails_when_power_is_unreadable(tmp_path):
    """Asking for energy alone with a dead sensor must be a hard error."""
    work, bin_dir = _fake_host(tmp_path, probe_ok=False)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}",
           "VENV": str(tmp_path / "venv"), "NORN_NO_UV": "1"}
    out = subprocess.run(["bash", str(work / "run_bench.sh"), "energy"],
                         cwd=work, env=env, capture_output=True, text=True)
    assert out.returncode == 1
    assert not list(work.glob("gpu_energy_*.json"))
    assert "sweep_5bit_optimal.py" not in (tmp_path / "calls.log").read_text()


def test_requirements_do_not_pin_torch():
    """`run_bench.sh` installs the driver-matched CUDA wheel first.

    A `torch==` line in requirements.txt would then be satisfied by (or replace)
    that wheel with a CPU build, and the energy script would measure nothing.
    """
    text = (BENCH / "requirements.txt").read_text()
    code = "\n".join(line for line in text.splitlines()
                     if not line.strip().startswith("#"))
    assert "torch" not in code.lower().replace("torchvision", ""), \
        "torch must be installed by the launcher, not by requirements.txt"
    for dep in ("numpy", "transformers", "pynvml", "psutil"):
        assert dep in code


# --------------------------------------------------------------------------- #
# Energy integration
# --------------------------------------------------------------------------- #
def _trace(pairs):
    return [energy.Sample(t=t, watts=w) for t, w in pairs]


def test_trapezoid_of_a_constant_trace_is_mean_times_duration():
    s = _trace([(0.0, 100.0), (1.0, 100.0), (2.0, 100.0)])
    e = energy.trapezoid_energy(s, 0.5, 1.5)
    assert e["energy_j"] == pytest.approx(100.0, rel=1e-12)
    assert e["mean_w"] == pytest.approx(100.0)
    assert e["duration_s"] == pytest.approx(1.0)


def test_trapezoid_uses_both_samples_inside_a_ramp():
    """100 W -> 200 W over one second is 150 J by hand (area of a trapezoid)."""
    s = _trace([(0.0, 100.0), (1.0, 200.0)])
    e = energy.trapezoid_energy(s, 0.0, 1.0)
    assert e["energy_j"] == pytest.approx(150.0)
    assert e["mean_w"] == pytest.approx(150.0)
    assert e["peak_w"] == pytest.approx(200.0)
    assert e["min_w"] == pytest.approx(100.0)


def test_trapezoid_interpolates_the_window_edges():
    """A window strictly inside a ramp must get the interpolated endpoints.

    Samples at t=0 (0 W) and t=2 (200 W); the window [0.5, 1.5] must integrate
    to 100 J (mean 100 W over 1 s), not to the 150 J of the full ramp.
    """
    s = _trace([(0.0, 0.0), (2.0, 200.0)])
    e = energy.trapezoid_energy(s, 0.5, 1.5)
    assert e["energy_j"] == pytest.approx(100.0)
    assert e["n_inside"] == 0, "no raw sample falls inside this window"


def test_trapezoid_holds_the_nearest_value_when_the_window_is_between_samples():
    s = _trace([(0.0, 50.0), (10.0, 50.0)])
    e = energy.trapezoid_energy(s, 4.0, 4.5)
    assert e["energy_j"] == pytest.approx(25.0)
    assert e["n_inside"] == 0


def test_trapezoid_rejects_an_empty_window_and_an_empty_trace():
    with pytest.raises(ValueError):
        energy.trapezoid_energy(_trace([(0.0, 1.0)]), 1.0, 1.0)
    with pytest.raises(ValueError):
        energy.trapezoid_energy([], 0.0, 1.0)


def test_dynamic_energy_subtracts_the_idle_baseline():
    """`DecodeRun` is where the reported J/token comes from; its split must be
    exact, because "dynamic" is the number a reader compares with an ASIC."""
    run = energy.DecodeRun(
        tokens=100, prefill_s=0.1, decode_s=2.0, total_s=2.1,
        prefill_energy_j=20.0, decode_energy_j=400.0, dynamic_energy_j=250.0,
        mean_w=200.0, peak_w=260.0,
        token_times=[0.02] * 100, per_token_j=[4.0] * 100,
    )
    d = run.to_dict(idle_w=75.0)
    assert d["j_per_token_total"] == pytest.approx(4.0)
    assert d["j_per_token_dynamic"] == pytest.approx(2.5)
    assert d["tokens_per_sec"] == pytest.approx(50.0)
    assert d["s_per_token"] == pytest.approx(0.02)
    assert d["per_token_j_median"] == pytest.approx(4.0)


def test_ci95_matches_a_hand_computed_interval():
    """Five values, so the t table (df=4) applies: 2.776445... * sd / sqrt(5).

    Hand check: values 1.0, 1.1, 0.9, 1.05, 0.95 -> mean 1.0, sd 0.079057,
    half-width 0.098165 -> [0.9018, 1.0982].
    """
    out = energy.ci95([1.0, 1.1, 0.9, 1.05, 0.95])
    assert out["mean"] == pytest.approx(1.0)
    assert out["sd"] == pytest.approx(0.079057, rel=1e-4)
    assert out["ci95"][0] == pytest.approx(0.90184, abs=1e-4)
    assert out["ci95"][1] == pytest.approx(1.09816, abs=1e-4)
    assert out["n"] == 5


def test_ci95_handles_one_sample_and_none():
    one = energy.ci95([2.5])
    assert one["mean"] == pytest.approx(2.5) and one["ci95"] == [2.5, 2.5]
    empty = energy.ci95([])
    assert empty["n"] == 0 and empty["mean"] is None


def test_sampler_health_flags_a_constant_reading():
    """A laptop GPU that reports one fixed value must be detectable.

    The script refuses to write an artefact in that case; this is the flag it
    keys on, so the flag itself is tested rather than the refusal path.
    """
    sampler = energy.PowerSampler()
    flat = _trace([(0.0, 60.0), (0.02, 60.0), (0.04, 60.0)])
    h = sampler.health(flat)
    assert h["constant_power"] is True and h["distinct_power_values"] == 1

    varied = _trace([(0.0, 60.0), (0.02, 95.0), (0.04, 61.0)])
    h = sampler.health(varied)
    assert h["constant_power"] is False and h["distinct_power_values"] == 3
    assert h["median_period_ms"] == pytest.approx(20.0)


def test_sampler_health_of_no_samples_is_not_a_crash():
    h = energy.PowerSampler().health([])
    assert h["n_samples"] == 0 and h["constant_power"] is None


def test_nvidia_smi_parser_ignores_unavailable_power():
    """`[N/A]` is what WSL2 reports on cards without a power sensor.

    Parsing it as 0 W would produce a plausible-looking zero-energy trace.
    """
    sampler = energy.PowerSampler()
    sampler._consume("2026/11/17 10:00:00.000, 55.32, P2, 61, 2100")
    assert len(sampler.samples) == 1
    s = sampler.samples[0]
    assert s.watts == pytest.approx(55.32)
    assert s.pstate == "P2" and s.temp_c == pytest.approx(61.0)
    assert s.clock_mhz == pytest.approx(2100.0)

    sampler._consume("2026/11/17 10:00:00.020, [N/A], P8, 45, 210")
    sampler._consume("garbage")
    assert len(sampler.samples) == 1, "unreadable power must not become a sample"


def test_energy_constant_is_the_t_table_not_a_fit():
    assert energy.T95_DF4 == pytest.approx(2.7764451051977987)


# --------------------------------------------------------------------------- #
# bench_env: NixOS loader, GPU discovery, laptop confounders
# --------------------------------------------------------------------------- #
def test_nixos_loader_dirs_are_absolute_and_exist():
    """A relative or missing entry on LD_LIBRARY_PATH makes the loader search the CWD.

    On this machine `import numpy` fails with "libstdc++.so.6: cannot open shared
    object file" from a stock venv, and succeeds once these dirs are prepended.
    So the contract is: absolute paths, and every one of them real.
    """
    import bench_env
    for d in bench_env.nixos_loader_dirs():
        assert os.path.isabs(d), d
        assert Path(d).is_dir(), d


def test_loader_path_env_prefixes_rather_than_replaces():
    """A user's existing LD_LIBRARY_PATH must survive: it may hold their driver."""
    import bench_env
    old = os.environ.get("LD_LIBRARY_PATH", "")
    try:
        os.environ["LD_LIBRARY_PATH"] = "/keep/me"
        value = bench_env.loader_path_env()
        if value:  # empty on a machine where the loader needs no help
            assert value.endswith("/keep/me")
    finally:
        if old:
            os.environ["LD_LIBRARY_PATH"] = old
        else:
            os.environ.pop("LD_LIBRARY_PATH", None)


def test_device_slug_is_a_safe_filename_fragment():
    """The artefact is named after the GPU, so the GPU name becomes a filename."""
    import bench_env
    cases = {
        "NVIDIA GeForce RTX 5060 Laptop GPU": "rtx_5060_laptop_gpu",
        "NVIDIA GeForce RTX 4060": "rtx_4060",
        "NVIDIA H100 80GB HBM3": "h100_80gb_hbm3",
    }
    for name, slug in cases.items():
        assert bench_env.device_slug(name) == slug
        assert "/" not in slug and " " not in slug


def test_laptop_names_are_recognised():
    import bench_env
    assert bench_env.looks_like_laptop("NVIDIA GeForce RTX 5060 Laptop GPU")
    assert bench_env.looks_like_laptop("NVIDIA GeForce RTX 4090 Max-Q")
    assert not bench_env.looks_like_laptop("NVIDIA GeForce RTX 4090")


def test_vram_estimator_orders_fp32_above_fp16_and_never_underestimates_weights():
    import bench_env
    n = 494_032_768
    fp32 = bench_env.vram_need_gib(n, "fp32")
    fp16 = bench_env.vram_need_gib(n, "fp16")
    assert fp32["total_gib"] > fp16["total_gib"]
    for table in (fp32, fp16):
        assert table["weights_gib"] > 0
        assert table["total_gib"] > table["weights_gib"]


def test_pick_dtype_prefers_fp32_because_the_published_baseline_is_fp32():
    """fp32 is a comparability choice, not a speed choice.

    The published 19.3188 baseline is fp32; a fp16 run has a different baseline.
    So fp32 is chosen whenever it fits, and only then is fp16 used.
    """
    import bench_env
    small = 494_032_768
    dtype, table = bench_env.pick_dtype(small, free_gib=8.0)
    assert dtype == "fp32", table
    dtype, table = bench_env.pick_dtype(small, free_gib=2.0)
    assert dtype == "fp16", table


def test_battery_state_is_none_or_complete():
    """A desktop returns None; a laptop returns both batteries and mains."""
    import bench_env
    bat = bench_env.battery_state()
    if bat is None:
        return
    assert "batteries" in bat and "mains" in bat
    assert isinstance(bat["batteries"], list)
    for b in bat["batteries"]:
        assert "name" in b and "status" in b


def test_clock_drop_detects_throttling_and_says_nothing_when_unmeasured():
    import bench_env
    assert bench_env.clock_drop([])["throttled"] is None

    class S:
        def __init__(self, c):
            self.clock_mhz = c

    steady = [S(2100)] * 30
    assert bench_env.clock_drop(steady)["throttled"] is False

    # 30% fall over the tail: a 42 W laptop card on a 512-token loop.
    throttle = ([S(2100)] * 20) + ([S(1450)] * 10)
    res = bench_env.clock_drop(throttle)
    assert res["throttled"] is True
    assert res["clock_drop_fraction"] > 0.30


def test_gpu_inventory_without_a_gpu_returns_a_hint_not_an_exception():
    """The test host has no GPU, and the report must still be produced."""
    import bench_env
    inv = bench_env.gpu_inventory(0)
    assert inv["os"]
    assert "is_nixos" in inv and "is_wsl" in inv
    if inv.get("nvidia_smi") is None:
        assert inv.get("error")
        assert inv.get("hint"), "a missing driver must say what to do per OS"


def test_driver_hint_names_the_os_specific_fix():
    import bench_env
    hint = bench_env.driver_hint()
    assert hint
    if bench_env.is_nixos():
        assert "hardware.nvidia" in hint or "hardware.graphics" in hint
    if bench_env.is_wsl():
        assert "Windows" in hint


def test_torch_probe_asks_for_a_real_matmul():
    """is_available() is not enough on a new architecture.

    A wheel without sm_120 enumerates the card and then fails at the first
    kernel. The probe must therefore launch one.
    """
    import bench_env
    assert "torch.randn" in bench_env.PYTORCH_PROBE
    assert "matmul_ok" in bench_env.PYTORCH_PROBE
    assert "".join(bench_env.PYTORCH_PROBE.split()).count("a@a") >= 1


def test_environment_report_records_what_the_artefact_must_cite():
    """The artefact has to name the driver and CUDA version, because the same
    script on a different driver is a different measurement."""
    env = energy.environment_report(0)
    for key in ("captured_utc", "platform", "python", "is_wsl"):
        assert key in env
    assert "torch" in env or "torch_error" in env


def test_model_fingerprint_changes_when_a_weight_file_changes(tmp_path):
    """A fingerprint that survives a weight edit would make "the model" a label,
    not a byte range."""
    (tmp_path / "config.json").write_text('{"a": 1}')
    (tmp_path / "model.safetensors").write_bytes(b"\x00" * 64)
    first = energy.model_fingerprint(tmp_path)
    assert set(first["files"]) == {"config.json", "model.safetensors"}
    assert len(first["sha256"]) == 64

    (tmp_path / "model.safetensors").write_bytes(b"\x01" * 64)
    second = energy.model_fingerprint(tmp_path)
    assert second["sha256"] != first["sha256"]
    assert second["files"]["config.json"] == first["files"]["config.json"]


def test_decode_run_dict_is_the_artefact_schema():
    run = energy.DecodeRun(
        tokens=512, prefill_s=0.02, decode_s=8.0, total_s=8.02,
        prefill_energy_j=5.0, decode_energy_j=1200.0, dynamic_energy_j=900.0,
        mean_w=150.0, peak_w=175.0, token_times=[8.0 / 512] * 512,
        per_token_j=[2.0] * 512,
    )
    d = run.to_dict(idle_w=40.0)
    for key in ("j_per_token_total", "j_per_token_dynamic", "tokens_per_sec",
                "mean_power_w", "peak_power_w", "idle_power_w", "decode_s"):
        assert key in d, key
    assert d["j_per_token_total"] == pytest.approx(1200.0 / 512)
    assert d["per_token_j_p95"] == pytest.approx(2.0)


# --------------------------------------------------------------------------- #
# 5-bit codecs
# --------------------------------------------------------------------------- #
def test_pack_unpack_round_trip_for_every_width_used():
    """Bit packing is where this script already broke once.

    `pack_bits` deposits each code pre-shifted; a decoder that forgets the final
    shift returns the previous code. Round-trip at the widths actually used, and
    at a width where codes straddle byte boundaries badly (5 bits, n=1000).
    """
    rng = np.random.default_rng(20261113)
    for bits, n in ((5, 1), (5, 7), (5, 1000), (3, 13), (8, 3), (1, 17)):
        codes = rng.integers(0, 1 << bits, size=n)
        buf = sweep.pack_bits(codes, bits)
        assert len(buf) == (n * bits + 7) // 8
        assert np.array_equal(sweep.unpack_bits(buf, bits, n), codes), \
            f"round trip failed at bits={bits} n={n}"


def test_pack_bits_rejects_an_oversize_code():
    with pytest.raises(ValueError):
        sweep.pack_bits(np.array([32]), 5)


def test_unpack_bits_rejects_a_short_buffer():
    with pytest.raises(ValueError):
        sweep.unpack_bits(b"\x00", 5, 100)


def test_every_format_round_trips_and_reconstructs():
    """Each codec must decode to its own reconstruction, exactly.

    `check()` raises if the payload does not round-trip; that is the assertion
    that matters here, because a codec whose encoder and decoder disagree would
    still produce a plausible SQNR while measuring a format it cannot ship.
    Rates are asserted separately (`test_no_format_costs_more_than_...`) at the
    real tensor size, because on a 64-row tensor the 64-byte codebook alone is
    0.2 b/w and would fail a rate gate that the model-scale format passes.
    """
    rng = np.random.default_rng(20261113)
    w = rng.normal(0.0, 0.021, size=(64, 896))
    for name, codec in sweep.build_formats().items():
        enc, rec = codec.check(w)
        assert rec.shape == w.shape
        if name.startswith("E_superblock"):
            assert enc.meta["pad_weights"] == 0, f"{name} pads the 896 column"
        assert sweep.sqnr_db(w, rec) > 10.0, f"{name} is not reconstructing"


def test_no_format_pads_the_896_column():
    """896 = 7x128 and 4864 = 38x128: the widths the divisibility bug was about.

    The old superblock of 256 left a half-empty superblock on all 24 layers that
    are 896 wide. Every format here must declare zero padding on both widths.
    """
    rng = np.random.default_rng(21)
    formats = sweep.build_formats()
    for width in (896, 4864):
        assert width % 128 == 0
        w = rng.normal(0.0, 0.021, size=(4, width))
        for name, codec in formats.items():
            enc = codec.encode(w)
            assert enc.meta["pad_weights"] == 0, \
                f"{name} pads width {width} by {enc.meta['pad_weights']}"


def test_bits_per_weight_is_derived_from_the_packed_bytes():
    """The rate must be measured from the payload, not asserted.

    Recompute `8 * len(payload) / n_weights` by hand for a small tensor and
    require the codec to agree, so a codec cannot quietly report a nicer number
    than the bytes it actually produced.
    """
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.021, size=(64, 896))
    for name, codec in sweep.build_formats().items():
        enc = codec.encode(w)
        by_hand = 8.0 * len(enc.payload) / w.size
        assert enc.bits_per_weight == pytest.approx(by_hand, rel=1e-12), name
        assert enc.n_bytes == len(enc.payload)


def test_lloyd_codebook_is_deterministic_sorted_and_32_levels():
    c = sweep.lloyd_centroids(32)
    assert len(c) == 32
    assert list(c) == sorted(c)
    assert c == sweep.lloyd_centroids(32)


def test_lloyd_scale_rule_is_amax_over_max_centroid():
    """The task fixes the scaling rule: a per-group scale is the group's amax
    divided by the largest centroid, with one global 32-centroid codebook.

    A learned per-group codebook would be a different codec with a different
    payload; this asserts the documented one so a reader can verify the rate.
    """
    rng = np.random.default_rng(11)
    w = rng.normal(0.0, 0.021, size=(64, 896))
    for name in ("P_lloyd_g32_i5", "P_lloyd_g64_i5"):
        codec = sweep.build_formats([name])[name]
        enc = codec.encode(w)
        group = enc.meta["group"]
        assert group in (32, 64)
        # One fp16 scale per group plus one shared fp16 codebook.
        expected = 5.0 + 16.0 / group + 64.0 * 8.0 / w.size
        assert enc.bits_per_weight == pytest.approx(expected, abs=0.01), name
        assert "centroid" in enc.meta["codebook"]


def test_controls_land_on_the_published_rates():
    """`P_uniform_g32_i5` is the already-published 5.5003 b/w row.

    If the new code lands at a different rate for the same scheme, its rows are
    not comparable with `a_formats.json`, and the harness check in the artefact
    would be meaningless.
    """
    rng = np.random.default_rng(3)
    w = rng.normal(size=(256, 896))
    enc = sweep.build_formats(["P_uniform_g32_i5"])["P_uniform_g32_i5"].encode(w)
    assert enc.bits_per_weight == pytest.approx(5.5003, abs=2e-3)
    enc64 = sweep.build_formats(["P_uniform_g64_i5"])["P_uniform_g64_i5"].encode(w)
    assert enc64.bits_per_weight == pytest.approx(5.2503, abs=2e-3)


def test_no_format_costs_more_than_the_reference_row_at_model_scale():
    """Rate at the real tensor size, where metadata amortises to nothing.

    The reference is the published 5.5003 b/w row that already clears Gate 1;
    a new format costing more would be outside the interval this sweep exists to
    close.
    """
    rng = np.random.default_rng(5)
    w = rng.normal(0.0, 0.021, size=(4864, 896))
    for name, codec in sweep.build_formats().items():
        bpp = codec.encode(w).bits_per_weight
        assert bpp <= 5.5003 + 1e-3, f"{name} = {bpp:.4f} b/w at model scale"


def test_asym_g128_is_the_cheapest_format_and_still_reconstructs():
    """4.63-5.50 is the hole. The cheapest new point must be inside it and above
    the cheapest already-published format (G_outlier_k1 at 4.5281), otherwise the
    sweep is measuring a format the ladder already covers."""
    rng = np.random.default_rng(13)
    w = rng.normal(0.0, 0.021, size=(4864, 896))
    rates = {n: c.encode(w).bits_per_weight
             for n, c in sweep.build_formats().items()}
    cheapest = min(rates, key=rates.get)
    assert rates[cheapest] == pytest.approx(5.1875, abs=1e-3), rates
    assert rates[cheapest] > 4.63, "must still fill the measured hole"


def test_bootstrap_ci_is_paired_and_deterministic():
    """A CI that moves between two identical calls cannot be cited."""
    rng = np.random.default_rng(17)
    base = list(rng.normal(3.0, 0.2, size=20))
    var = [b + 0.01 for b in base]
    a = sweep.bootstrap_ratio_ci(var, base, n_boot=500, seed=20261113)
    b = sweep.bootstrap_ratio_ci(var, base, n_boot=500, seed=20261113)
    assert a == b
    lo, hi = a
    assert lo <= hi
    assert lo < np.exp(0.01) < hi


def test_sqnr_and_nrmse_agree_on_a_perfect_reconstruction():
    w = np.linspace(-1.0, 1.0, 1000)
    assert sweep.sqnr_db(w, w.copy()) == "inf"
    assert sweep.nrmse(w, w.copy()) == pytest.approx(0.0)
    noisy = w + 0.01
    assert sweep.sqnr_db(w, noisy) < sweep.sqnr_db(w, w + 0.001)
    assert sweep.sqnr_db(np.zeros(4), np.zeros(4)) == "undefined_0_0"
    assert sweep.nrmse(w, noisy) == pytest.approx(
        np.linalg.norm(noisy - w) / np.linalg.norm(w))


def test_artefact_thresholds_match_gate_one():
    assert sweep.TARGET_RATIO == 1.05
    assert sweep.SEED == 20261113
    assert sweep.CONTEXT == 512
    assert sweep.WINDOWS_PER_REGION == 20
    assert sweep.MODEL_NAME == "Qwen/Qwen2.5-0.5B"
    assert sweep.FFN_NAMES == ("gate_proj", "up_proj", "down_proj")


# --------------------------------------------------------------------------- #
# The scaling preset (4/5/8-bit ladder for comparing model sizes)
# --------------------------------------------------------------------------- #
def test_default_formats_are_still_exactly_the_five_bit_sweep():
    """The published artefact has seven rows and its cheapest costs 5.1875 b/w.

    Adding the 4-bit and 8-bit rows for the scaling preset must not leak into
    this set: a 8.5 b/w row would break the invariant that nothing costs more
    than the 5.5003 control, and `test_asym_g128_is_the_cheapest_format...`
    would start measuring a different question without changing its name.
    """
    assert set(sweep.build_formats()) == {
        "E_superblock_i5", "P_lloyd_g32_i5", "P_lloyd_g64_i5",
        "D_asym_g64_i5", "D_asym_g128_i5", "P_uniform_g32_i5",
        "P_uniform_g64_i5",
    }


def test_scaling_preset_reproduces_the_published_4_and_8_bit_rates():
    """The point of the ladder is comparability with `a_formats.json`.

    If the 4-bit row here is not 4.1253 b/w (or the 8-bit row not 8.5002), the
    numbers cannot be put next to the published ones and the scaling question is
    not being asked with the same quantiser.
    """
    rng = np.random.default_rng(3)
    w = rng.normal(0.0, 0.021, size=(4864, 896))
    expected = {"A_uniform_g128_4bit": 4.1253,
                "C_uniform_g32_4bit": 4.5003,
                "D_asym_g32_4bit": 4.6253,
                "P_uniform_g32_i5": 5.5003,
                "P_int8_g32": 8.5002}
    for name, rate in expected.items():
        codec = sweep.build_scaling_formats([name])[name]
        assert codec.encode(w).bits_per_weight == pytest.approx(rate, abs=2e-3), name


def test_scaling_preset_is_not_the_default_preset():
    assert sweep.PRESET_5BIT != sweep.PRESET_SCALING
    assert "P_int8_g32" not in sweep.build_formats()
    assert "P_int8_g32" in sweep.build_scaling_formats()


def test_scaling_ladder_answers_the_size_question_in_four_points():
    """Four formats, in the order a reader needs them: ceiling, failure, best
    4-bit attempt, cheapest passing. A larger set would quadruple the runtime of
    a 7B run for rows the decision does not use."""
    assert sweep.SCALING_FORMATS == ("P_int8_g32", "A_uniform_g128_4bit",
                                     "D_asym_g32_4bit", "P_uniform_g32_i5")
    assert set(sweep.formats_for_preset(sweep.PRESET_SCALING)) == set(
        sweep.SCALING_FORMATS)


def test_4_bit_asymmetric_is_a_4_bit_codec_not_a_relabelled_5_bit_one():
    """`AsymmetricI5` used to hard-code a 5-bit code range.

    Reusing it under a 4-bit name would report ~5.6 b/w for a format called
    "4-bit" — exactly the label drift this project exists to prevent. The 4-bit
    codec must store 4-bit codes and a 4-bit zero point, giving 4.6253 b/w.
    """
    codec = sweep.build_scaling_formats(["D_asym_g32_4bit"])["D_asym_g32_4bit"]
    assert codec.bits == 4 and codec.qmax == 15
    assert codec.zp_bits == 4
    rng = np.random.default_rng(9)
    w = rng.normal(0.0, 0.021, size=(64, 896))
    enc, rec = codec.check(w)
    assert enc.bits_per_weight == pytest.approx(4.6253, abs=2e-3)
    assert sweep.sqnr_db(w, rec) > 10.0


def test_smoke_run_does_not_call_a_short_window_a_broken_harness():
    """With `--limit-windows` the 1.0324 control cannot reproduce.

    One window has a different baseline, so the ratio drifts (measured: 1.0132
    on region 1). The old code reported that as
    `harness_matches_publication: False`, which reads like "the code is broken"
    when the real statement is "not comparable". The artefact must distinguish
    the two.
    """
    smoke = Path("/tmp/opencode/scaling_smoke.json")
    if not smoke.exists():
        pytest.skip("smoke artefact not present on this host")
    import json
    d = json.loads(smoke.read_text())
    hc = d["harness_check"]
    assert hc["comparable_window_count"] is False
    assert hc["harness_matches_publication"] is None
    assert "not comparable" in hc["verdict"]


def test_the_rate_offset_against_the_published_table_is_recorded():
    """This encoder is 0.0003 b/w below `a_formats.json` for every format.

    The cause is a 137-byte per-tensor frame header the published packer writes
    and this one does not. The offset is flat per tensor, so it moves no verdict,
    but mixing the two tables without it would look like the codec changed.
    """
    src = (BENCH / "sweep_5bit_optimal.py").read_text()
    assert "rate_note" in src
    assert "137-byte" in src or "137" in src
    assert "0.0003" in src


def test_output_name_separates_model_dtype_and_preset():
    """A 7B fp16 run must not overwrite a 0.5B fp32 run.

    The old code always wrote `sweep_5bit_optimal.json`; every new measurement
    silently replaced the previous one.
    """
    a = sweep.default_out_name("Qwen/Qwen2.5-0.5B", "fives", "fp32", "cuda")
    b = sweep.default_out_name("Qwen/Qwen2.5-7B", "scaling", "fp16", "cuda")
    assert a != b
    assert "0_5b" in a and "fives" in a and "fp32" in a
    assert "7b" in b and "scaling" in b and "fp16" in b
    assert "/" not in a and "/" not in b


def test_corpus_hash_is_pinned_to_the_repo_corpus():
    """A different WikiText-2 file silently invalidates comparability with
    `a_formats.json`, so the hash is in the source, not in an env var."""
    assert len(sweep.REPO_CORPUS_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in sweep.REPO_CORPUS_SHA256)


def test_self_test_passes():
    """The shipped self-test is the smoke test a GPU user runs first."""
    assert sweep.self_test() == 0
