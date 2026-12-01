"""Measure the energy of one real decode on the GPU that is actually present.

WHAT THIS PRODUCES
------------------
The first artefact in this repository with ``"provenance": "MEASURED"``: a
wall-clock power trace of a real model decoding on real silicon, integrated by
trapezoid over a window closed by ``torch.cuda.synchronize()``. It refuses to
produce anything else:

* If power cannot be read, it exits non-zero. It does not substitute TDP.
* If the reading is constant (some laptop GPUs report one value), it exits
  non-zero unless ``--allow-constant-power`` is passed, and the constant is then
  recorded in the artefact.
* If the GPU is a laptop part, the power cap, the AC state and the clock drift
  are recorded, because 42 W and 115 W are different measurements of the same
  model and the number means nothing without the cap.

WHAT CHANGED FROM THE WSL2/4060 VERSION
---------------------------------------
The script used to be hard-coded to one machine: ``MODEL_NAME`` a constant, the
artefact named ``gpu_rtx4060_energy.json``, ``power.draw`` read through a Windows
driver, and no notion of a laptop. It now:

* discovers ``nvidia-smi`` wherever it is (NixOS keeps it off PATH),
* names the artefact after the GPU that produced it,
* picks fp32/fp16 by what actually fits in VRAM, and says which it picked,
* records battery/AC state and the clock drop, because a laptop throttles,
* works with no ``pynvml`` at all by falling back to ``nvidia-smi -lms``.

POWER SAMPLING — TWO BACKENDS
-----------------------------
1. ``pynvml`` — ``nvmlDeviceGetPowerUsage(handle)`` in a Python thread, ~20 ms.
   Fastest and cheapest; present whenever the ``nvidia-ml-py`` wheel installed.
2. ``nvidia-smi --query-gpu=timestamp,power.draw,pstate,temperature.gpu,
   clocks.current.graphics --format=csv,noheader,nounits -lms 20`` in a
   subprocess, parsed line by line. Works with only the driver installed.

Both record a monotone ``time.perf_counter()`` stamp on receipt and integrate on
that clock, because the measurement window is also on ``perf_counter``. The raw
device timestamps are kept so the sampling period can be audited independently.

PROTOCOL (``06_NEXT/ROADMAP.md`` step 0)
----------------------------------------
    a) settle, then idle for 10 s       -> P_idle (before weights are in VRAM)
    b) load the model                   -> dtype chosen from free VRAM
    c) settle, then idle for 10 s       -> P_idle after load (used for dynamic)
    d) warmup: >= 32 decoded tokens, torch.cuda.synchronize()
    e) 5 runs. Each run:
         prefill the prompt, synchronize
         start the power window, decode exactly N=512 tokens (greedy)
         synchronize, close the window
    f) trapezoid integration per run -> total_energy_j, dynamic_energy_j,
       j_per_token_total, j_per_token_dynamic, tokens_per_sec, mean/peak power,
       95% CI over the runs (t distribution)

Greedy decoding is not stylistic: sampling would make the token count and the
FLOP count depend on a random draw, and the point is a repeatable J/token.
Prefill is reported separately and excluded from ``j_per_token_*``, because it is
a once-per-prompt cost.

Run:
    ./run_bench.sh                 # probe, energy, sweep
    ./run_bench.sh energy          # only the power measurement
    python measure_gpu_energy.py --probe-only   # check the sensor first
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import bench_env

#: Default model for the energy measurement. Small on purpose: the point of this
#: script is a reproducible J/token, not a product benchmark, and a small model
#: keeps the run at ~12 minutes on a 42 W laptop card.
MODEL_NAME = "Qwen/Qwen2.5-0.5B"
DEFAULT_TOKENS = 512
DEFAULT_RUNS = 5
IDLE_SECONDS = 10.0
SETTLE_SECONDS = 5.0
WARMUP_TOKENS = 32
SAMPLE_INTERVAL_MS = 20
PROMPT = "The following is a passage from an encyclopedia article.\n\n"

#: 95% two-sided t for n=5 (df=4). Hard-coded so the script has no scipy
#: dependency; the value is the standard table entry, not a fitted constant.
T95_DF4 = 2.7764451051977987

#: Artefact base name. The device slug is appended at run time, so two GPUs
#: cannot overwrite each other's measurement.
OUT_STEM = "gpu_energy"


# --------------------------------------------------------------------------- #
# Power sampling
# --------------------------------------------------------------------------- #
@dataclass
class Sample:
    t: float          # time.perf_counter() on receipt
    watts: float
    pstate: str = ""
    temp_c: float | None = None
    clock_mhz: float | None = None
    device_ts: str = ""


class PowerSampler:
    """Collect ``power.draw`` samples in a background thread until stopped."""

    def __init__(self, interval_ms: int = SAMPLE_INTERVAL_MS,
                 prefer: str = "auto", device_index: int = 0) -> None:
        self.interval_ms = int(interval_ms)
        self.prefer = prefer
        self.device_index = int(device_index)
        self.backend = ""
        self.samples: list[Sample] = []
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen | None = None
        self._nvml = None
        self._handle = None
        self._lock = threading.Lock()

    # -- backends ---------------------------------------------------------- #
    def _init_pynvml(self) -> bool:
        try:
            import pynvml  # type: ignore
        except Exception as exc:  # noqa: BLE001 - any import failure falls back
            self.error = f"pynvml import failed: {exc}"
            return False
        try:
            pynvml.nvmlInit()
            if self.device_index >= pynvml.nvmlDeviceGetCount():
                self.error = (f"pynvml sees {pynvml.nvmlDeviceGetCount()} "
                              f"devices, index {self.device_index} impossible")
                return False
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            # One synchronous read: prove the call works before starting a run.
            watts = pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
            if not (watts >= 0.0):
                self.error = f"pynvml returned implausible power {watts!r} W"
                return False
            self.backend = "pynvml"
            return True
        except Exception as exc:  # noqa: BLE001 - NVML raises many types
            self.error = f"pynvml power read failed: {exc}"
            self._nvml = None
            self._handle = None
            return False

    def _init_smi(self) -> bool:
        exe = bench_env.find_nvidia_smi()
        if exe is None:
            self.error = (self.error + "; " if self.error else "") + \
                "nvidia-smi not found on PATH or in the usual locations"
            return False
        fields = ("timestamp,power.draw,pstate,temperature.gpu,"
                  "clocks.current.graphics")
        cmd = [exe, f"--query-gpu={fields}", "--format=csv,noheader,nounits",
               "-lms", str(self.interval_ms)]
        if self.device_index:
            cmd.insert(1, f"--id={self.device_index}")
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, bufsize=1,
            )
        except Exception as exc:  # noqa: BLE001
            self.error = f"nvidia-smi spawn failed: {exc}"
            return False
        # First line must arrive quickly, otherwise -lms is unsupported here.
        line = proc.stdout.readline() if proc.stdout else ""
        if not line.strip():
            err = (proc.stderr.read() if proc.stderr else "") or "(no stderr)"
            proc.kill()
            self.error = f"nvidia-smi produced no CSV line: {err.strip()[:300]}"
            return False
        self._proc = proc
        self.backend = "nvidia-smi"
        # The first line was consumed to prove the sampler works; hand it to the
        # reader thread so the trace has no hole at its start.
        self._pending_first = line
        return True

    def start(self) -> "PowerSampler":
        ok = False
        if self.prefer in ("auto", "pynvml"):
            ok = self._init_pynvml()
            if not ok and self.prefer == "pynvml":
                raise SystemExit(f"power sampling unavailable: {self.error}")
        if not ok and self.prefer in ("auto", "nvidia-smi"):
            ok = self._init_smi()
        if not ok:
            raise SystemExit(
                "no power backend works.\n"
                f"last error: {self.error}\n"
                + bench_env.driver_hint() + "\n"
                "Refusing to write an artefact: a fabricated energy number is "
                "worse than no number."
            )
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        if self.backend == "pynvml":
            self._loop_pynvml()
        else:
            self._loop_smi()

    def _loop_pynvml(self) -> None:
        nv = self._nvml
        h = self._handle
        period = self.interval_ms / 1000.0
        while not self._stop.is_set():
            now = time.perf_counter()
            try:
                watts = nv.nvmlDeviceGetPowerUsage(h) / 1000.0
                with self._lock:
                    self.samples.append(Sample(t=now, watts=watts))
            except Exception as exc:  # noqa: BLE001
                self.error = f"pynvml sample failed mid-run: {exc}"
            self._stop.wait(period)

    def _loop_smi(self) -> None:
        proc = self._proc
        assert proc is not None and proc.stdout is not None
        pending = getattr(self, "_pending_first", None)
        self._pending_first = None
        if pending:
            self._consume(pending)
        for line in proc.stdout:
            if self._stop.is_set():
                break
            self._consume(line)

    def _consume(self, line: str) -> None:
        parts = [p.strip() for p in line.strip().split(",")]
        if len(parts) < 5:
            return
        try:
            watts = float(parts[1])
        except (TypeError, ValueError):
            return  # "[N/A]" on a GPU without a power sensor
        now = time.perf_counter()
        temp = _try_float(parts[3])
        clock = _try_float(parts[4])
        with self._lock:
            self.samples.append(Sample(t=now, watts=watts, pstate=parts[2],
                                       temp_c=temp, clock_mhz=clock,
                                       device_ts=parts[0]))

    def stop(self) -> list[Sample]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:  # noqa: BLE001
                pass
            self._nvml = None
        with self._lock:
            return list(self.samples)

    def snapshot(self) -> list[Sample]:
        with self._lock:
            return list(self.samples)

    # -- derived ----------------------------------------------------------- #
    def health(self, samples: list[Sample] | None = None) -> dict:
        s = self.samples if samples is None else samples
        if not s:
            return {"n_samples": 0, "median_period_ms": None,
                    "distinct_power_values": 0, "constant_power": None}
        periods = [b.t - a.t for a, b in zip(s, s[1:])]
        values = {round(x.watts, 3) for x in s}
        return {
            "n_samples": len(s),
            "median_period_ms": (round(1000.0 * statistics.median(periods), 3)
                                 if periods else None),
            "max_gap_ms": (round(1000.0 * max(periods), 3) if periods else None),
            "distinct_power_values": len(values),
            "constant_power": len(values) == 1,
            "min_w": round(min(x.watts for x in s), 3),
            "max_w": round(max(x.watts for x in s), 3),
        }


def _try_float(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- #
# Energy integration
# --------------------------------------------------------------------------- #
def trapezoid_energy(samples: list[Sample], t0: float, t1: float) -> dict:
    """Integrate power over ``[t0, t1]`` by trapezoid, in joules.

    Samples outside the window are clipped away; the two boundaries are filled by
    linear interpolation between the nearest inside/outside samples, or by
    zero-order hold when only one side exists. If no sample lands inside but the
    window is bracketed on both sides, both edges are interpolated and the ramp
    between them is integrated — a short window between samples is exactly the
    case a 20 ms sampler hits on a 100 ms measurement, and holding one endpoint
    there would report a flat (or zero) interval. If samples exist on one side
    only there is nothing to interpolate, and the nearest value is held; the
    caller can see which case it got from ``n_inside``.
    """
    if t1 <= t0:
        raise ValueError(f"empty window: t0={t0!r} t1={t1!r}")
    if not samples:
        raise ValueError("no power samples")
    inside = [s for s in samples if t0 <= s.t <= t1]
    left = [s for s in samples if s.t < t0]
    right = [s for s in samples if s.t > t1]
    if not inside:
        # No sample fell inside the window. If the window is bracketed by
        # samples on both sides, the power still moved across it and holding one
        # endpoint would report a flat interval (or zero, if that endpoint is
        # zero) — so interpolate both edges and integrate the ramp. With samples
        # on one side only there is nothing to interpolate and nearest-hold is
        # the honest answer; `n_inside` tells the caller which case it got.
        if left and right:
            a = _interp(left[-1], right[0], t0)
            b = _interp(left[-1], right[0], t1)
            energy = 0.5 * (a.watts + b.watts) * (t1 - t0)
            return {"energy_j": energy, "n_inside": 0, "mean_w": energy / (t1 - t0),
                    "peak_w": max(a.watts, b.watts),
                    "min_w": min(a.watts, b.watts), "duration_s": t1 - t0}
        nearest = min(samples, key=lambda s: min(abs(s.t - t0), abs(s.t - t1)))
        return {"energy_j": nearest.watts * (t1 - t0), "n_inside": 0,
                "mean_w": nearest.watts, "peak_w": nearest.watts,
                "min_w": nearest.watts, "duration_s": t1 - t0}

    pts = list(inside)
    if left:
        pts.insert(0, _interp(left[-1], inside[0], t0))
    else:
        pts.insert(0, Sample(t=t0, watts=inside[0].watts))
    if right:
        pts.append(_interp(inside[-1], right[0], t1))
    else:
        pts.append(Sample(t=t1, watts=inside[-1].watts))

    energy = 0.0
    for a, b in zip(pts, pts[1:]):
        energy += 0.5 * (a.watts + b.watts) * (b.t - a.t)
    dur = t1 - t0
    return {
        "energy_j": energy,
        "n_inside": len(inside),
        "mean_w": energy / dur,
        "peak_w": max(s.watts for s in pts),
        "min_w": min(s.watts for s in pts),
        "duration_s": dur,
    }


def _interp(a: Sample, b: Sample, t: float) -> Sample:
    span = b.t - a.t
    if span <= 0:
        return Sample(t=t, watts=a.watts)
    f = (t - a.t) / span
    return Sample(t=t, watts=a.watts + f * (b.watts - a.watts))


def ci95(values: list[float]) -> dict:
    """Mean and two-sided 95% CI over the five runs (t, df=4)."""
    n = len(values)
    if n == 0:
        return {"mean": None, "sd": None, "ci95": [None, None], "n": 0}
    mean = statistics.fmean(values)
    if n == 1:
        return {"mean": mean, "sd": 0.0, "ci95": [mean, mean], "n": 1}
    sd = statistics.stdev(values)
    half = T95_DF4 * sd / math.sqrt(n) if n == 5 else \
        1.96 * sd / math.sqrt(n)
    return {"mean": mean, "sd": sd, "ci95": [mean - half, mean + half], "n": n}


# --------------------------------------------------------------------------- #
# Environment, model, generation
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_fingerprint(snapshot: Path) -> dict:
    """SHA-256 over the checkpoint's weight files, in sorted name order.

    Hashing ``model.safetensors`` costs ~2 s for 942 MB and is the only way to
    make "the model" in the artefact mean one specific set of bytes. Config and
    tokenizer files are hashed too, because a tokenizer change moves the prompt
    and therefore the measured token sequence.
    """
    files = sorted([p for p in snapshot.iterdir()
                    if p.suffix in (".safetensors", ".json", ".txt")])
    per_file = {p.name: sha256_file(p) for p in files}
    h = hashlib.sha256()
    for name in sorted(per_file):
        h.update(name.encode())
        h.update(per_file[name].encode())
    return {"sha256": h.hexdigest(), "files": per_file}


def environment_report(gpu_index: int = 0) -> dict:
    """Everything the artefact must cite to be re-interpretable later.

    Kept as a function (not a dict built inline) because the tests call it on a
    machine with no GPU and it must not raise there.
    """
    env: dict = {
        "captured_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "is_wsl": bench_env.is_wsl(),
        "is_nixos": bench_env.is_nixos(),
        "os": bench_env.os_label(),
        "ld_library_path": os.environ.get("LD_LIBRARY_PATH", ""),
        "inventory": bench_env.gpu_inventory(gpu_index),
        "battery": bench_env.battery_state(),
    }
    try:
        import torch  # noqa: F401
        env["torch"] = torch.__version__
        env["torch_cuda"] = torch.version.cuda
        env["cuda_available"] = bool(torch.cuda.is_available())
        # TF32 changes fp32 arithmetic silently and would make this measurement
        # incomparable with an fp32 baseline taken with it disabled.
        env["allow_tf32"] = {
            "matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn": bool(torch.backends.cudnn.allow_tf32),
        } if torch.cuda.is_available() else None
        if torch.cuda.is_available():
            env["device_name"] = torch.cuda.get_device_name(gpu_index)
            props = torch.cuda.get_device_properties(gpu_index)
            env["device_total_memory_gb"] = round(
                props.total_memory / 1024**3, 3)
            env["device_capability"] = f"{props.major}.{props.minor}"
            env["torch_arch_list"] = list(torch.cuda.get_arch_list())
    except Exception as exc:  # noqa: BLE001
        env["torch_error"] = str(exc)
    return env


def free_vram_gib(torch, gpu_index: int = 0) -> float:
    free, _total = torch.cuda.mem_get_info(gpu_index)
    return free / 1024**3


@dataclass
class DecodeRun:
    tokens: int
    prefill_s: float
    decode_s: float
    total_s: float
    prefill_energy_j: float
    decode_energy_j: float
    dynamic_energy_j: float
    mean_w: float
    peak_w: float
    token_times: list[float] = field(default_factory=list)
    per_token_j: list[float] = field(default_factory=list)

    def to_dict(self, idle_w: float) -> dict:
        tt = self.decode_s / self.tokens if self.tokens else float("nan")
        return {
            "tokens": self.tokens,
            "prefill_s": self.prefill_s,
            "decode_s": self.decode_s,
            "total_s": self.total_s,
            "prefill_energy_j": self.prefill_energy_j,
            "decode_energy_j": self.decode_energy_j,
            "dynamic_energy_j": self.dynamic_energy_j,
            "mean_power_w": self.mean_w,
            "peak_power_w": self.peak_w,
            "idle_power_w": idle_w,
            "tokens_per_sec": self.tokens / self.decode_s,
            "s_per_token": tt,
            "j_per_token_total": self.decode_energy_j / self.tokens,
            "j_per_token_dynamic": self.dynamic_energy_j / self.tokens,
            "per_token_j_median": (statistics.median(self.per_token_j)
                                   if self.per_token_j else None),
            "per_token_j_p95": (_percentile(self.per_token_j, 95)
                                if self.per_token_j else None),
        }


def _percentile(values: list[float], q: float) -> float:
    if not values:
        raise ValueError("empty")
    s = sorted(values)
    k = (len(s) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def load_model(model_name: str, dtype_name: str, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16,
             "fp32": torch.float32}[dtype_name]
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=dtype, attn_implementation="eager",
    )
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def encode_prompt(tok, text: str, device: str):
    import torch
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
    return ids.to(device)


def warmup(model, ids, tokens: int) -> int:
    """Decode `tokens` greedily, synchronised, and return how many were produced."""
    import torch
    out = model(input_ids=ids, use_cache=True)
    past = out.past_key_values
    nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    produced = 1
    while produced < tokens:
        out = model(input_ids=nxt, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        produced += 1
    torch.cuda.synchronize()
    return produced


def decode_once(model, ids, tokens: int, sampler: PowerSampler,
                idle_w: float) -> DecodeRun:
    """One measured run: prefill, then `tokens` greedy steps inside the window.

    Deliberately uses the manual cache loop instead of ``generate()``: it
    produces exactly ``tokens`` tokens (EOS is ignored, because a token count
    that moves with the text is not a benchmark), it gives a per-token timestamp,
    and it does not depend on which ``generate`` keyword arguments the installed
    transformers version happens to accept.
    """
    import torch
    torch.cuda.synchronize()

    t_start = time.perf_counter()
    out = model(input_ids=ids, use_cache=True)
    torch.cuda.synchronize()
    t_prefill = time.perf_counter()
    prefill_e = trapezoid_energy(sampler.snapshot(), t_start, t_prefill)

    past = out.past_key_values
    nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    stamp = t0
    token_times: list[float] = []
    per_token_j: list[float] = []
    for _ in range(tokens):
        out = model(input_ids=nxt, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()
        now = time.perf_counter()
        token_times.append(now - stamp)
        stamp = now
    t1 = stamp
    total = trapezoid_energy(sampler.snapshot(), t0, t1)

    # Per-token energy: integrate each token's own interval. The first interval
    # starts at t0 (after prefill), the last ends at t1.
    edges = [t0] + [t0 + sum(token_times[:i + 1]) for i in range(tokens)]
    samples = sampler.snapshot()
    for a, b in zip(edges, edges[1:]):
        try:
            per_token_j.append(trapezoid_energy(samples, a, b)["energy_j"])
        except ValueError:
            pass

    return DecodeRun(
        tokens=tokens,
        prefill_s=t_prefill - t_start,
        decode_s=t1 - t0,
        total_s=t1 - t_start,
        prefill_energy_j=prefill_e["energy_j"],
        decode_energy_j=total["energy_j"],
        dynamic_energy_j=max(0.0, total["energy_j"] - idle_w * total["duration_s"]),
        mean_w=total["mean_w"],
        peak_w=total["peak_w"],
        token_times=token_times,
        per_token_j=per_token_j,
    )


def measure_idle(sampler: PowerSampler, seconds: float, label: str) -> dict:
    t0 = time.perf_counter()
    samples_start = len(sampler.snapshot())
    time.sleep(seconds)
    t1 = time.perf_counter()
    samples = sampler.snapshot()[samples_start:]
    if not samples:
        raise SystemExit(f"no power samples during idle window {label!r}")
    e = trapezoid_energy(samples, t0, t1)
    return {
        "label": label,
        "window_s": t1 - t0,
        "n_samples": len(samples),
        "mean_w": e["mean_w"],
        "median_w": statistics.median(x.watts for x in samples),
        "min_w": e["min_w"],
        "max_w": e["peak_w"],
        "std_w": statistics.stdev([x.watts for x in samples])
        if len(samples) > 1 else 0.0,
        "pstate_mode": statistics.mode([x.pstate for x in samples])
        if samples and samples[0].pstate else None,
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=MODEL_NAME,
                    help="HF model id or local path")
    ap.add_argument("--tokens", type=int, default=DEFAULT_TOKENS)
    ap.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    ap.add_argument("--dtype", choices=("auto", "fp16", "bf16", "fp32"),
                    default="auto",
                    help="auto picks fp32 when it fits (comparable with the "
                         "published baseline), else fp16")
    ap.add_argument("--batch", type=int, default=1,
                    help="only 1 is supported: J/token is defined per sequence")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu-index", type=int, default=0)
    ap.add_argument("--backend", choices=("auto", "pynvml", "nvidia-smi"),
                    default="auto")
    ap.add_argument("--interval-ms", type=int, default=SAMPLE_INTERVAL_MS)
    ap.add_argument("--idle-seconds", type=float, default=IDLE_SECONDS)
    ap.add_argument("--out", default=None,
                    help="default: gpu_energy_<device-slug>.json")
    ap.add_argument("--probe-only", action="store_true",
                    help="verify that power sampling works, then exit")
    ap.add_argument("--allow-constant-power", action="store_true",
                    help="accept a sampler that returns one value (recorded)")
    ap.add_argument("--no-battery-check", action="store_true",
                    help="run on battery anyway (recorded, strongly discouraged)")
    args = ap.parse_args(argv)

    if args.batch != 1:
        raise SystemExit("--batch must be 1: a per-token energy needs one sequence")

    inventory = bench_env.gpu_inventory(args.gpu_index)
    if inventory.get("error"):
        print(f"GPU not visible: {inventory['error']}", file=sys.stderr)
        print(inventory.get("hint", ""), file=sys.stderr)
        raise SystemExit(3)

    battery = bench_env.battery_state()
    if battery and battery.get("on_ac") is False and not args.no_battery_check:
        raise SystemExit(
            "the laptop is on battery, and on battery the GPU power cap is "
            "usually cut — the same model would produce a different J/token.\n"
            "Plug in the charger, or pass --no-battery-check to record a run "
            "that is known to be incomparable.")

    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is not available. This script exists to measure a GPU; it will "
            "not fall back to the CPU and label the result MEASURED.")

    slug = bench_env.device_slug(inventory.get("name") or "gpu")
    out_path = Path(args.out or f"{OUT_STEM}_{slug}.json")

    # dtype: fp32 is preferred because the published baseline is fp32.
    free_gib = free_vram_gib(torch, args.gpu_index)
    n_params = None
    dtype_choice = args.dtype
    dtype_table: dict = {}
    if args.dtype == "auto":
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(args.model)
        n_params = bench_env.estimate_params(cfg)
        dtype_choice, dtype_table = bench_env.pick_dtype(
            n_params, free_gib, context=512)
        print(f"vram free {free_gib:.2f} GiB, model ~{n_params / 1e9:.2f}B "
              f"params -> dtype {dtype_choice}", flush=True)

    env = environment_report(args.gpu_index)

    sampler = PowerSampler(args.interval_ms, args.backend, args.gpu_index).start()
    print(f"power backend: {sampler.backend}", flush=True)

    if args.probe_only:
        time.sleep(2.0)
        samples = sampler.stop()
        health = sampler.health(samples)
        print(json.dumps({"backend": sampler.backend, "health": health,
                          "gpu": inventory.get("name"),
                          "power_limit_w": inventory.get("power_limit_w"),
                          "looks_laptop": inventory.get("looks_laptop")},
                         indent=2))
        if not samples:
            print("FAIL: no samples", file=sys.stderr)
            return 1
        if health["constant_power"]:
            print("WARNING: constant power reading; a real trace is unlikely",
                  file=sys.stderr)
            return 2
        return 0

    # (a) idle before the weights are in VRAM
    time.sleep(SETTLE_SECONDS)
    idle_before = measure_idle(sampler, args.idle_seconds, "before_load")

    # (b) real model
    print(f"loading {args.model} as {dtype_choice}", flush=True)
    model, tok = load_model(args.model, dtype_choice, args.device)
    snapshot = Path(getattr(model.config, "_name_or_path", args.model))
    try:
        fingerprint = model_fingerprint(snapshot)
    except Exception as exc:  # noqa: BLE001 - remote cache layouts vary
        fingerprint = {"error": f"could not hash checkpoint at {snapshot}: {exc}",
                       "note": "revision is recorded instead"}
    fingerprint["name"] = args.model
    fingerprint["revision"] = getattr(model.config, "_commit_hash", None)
    fingerprint["dtype"] = dtype_choice
    fingerprint["n_parameters"] = sum(p.numel() for p in model.parameters())

    ids = encode_prompt(tok, PROMPT, args.device)

    # (c) idle after load, settled: this is the P_idle used for dynamic energy
    time.sleep(SETTLE_SECONDS)
    idle_after = measure_idle(sampler, args.idle_seconds, "after_load")
    idle_w = idle_after["mean_w"]

    # (d) warmup
    produced = warmup(model, ids, WARMUP_TOKENS)
    print(f"warmup: {produced} tokens", flush=True)
    time.sleep(1.0)

    # (e) measured runs
    runs: list[DecodeRun] = []
    for i in range(args.runs):
        run = decode_once(model, ids, args.tokens, sampler, idle_w)
        runs.append(run)
        d = run.to_dict(idle_w)
        print(f"run {i + 1}/{args.runs}: {d['j_per_token_total']:.3f} J/token, "
              f"{d['tokens_per_sec']:.1f} tok/s, {d['mean_power_w']:.1f} W",
              flush=True)
        time.sleep(1.0)

    samples = sampler.stop()
    health = sampler.health(samples)
    throttle = bench_env.clock_drop(samples)

    if health["constant_power"]:
        message = ("power reading was constant across the whole run "
                   f"({health['min_w']} W): the driver may be reporting a "
                   "placeholder rather than a measurement")
        if not args.allow_constant_power:
            raise SystemExit("FAIL: " + message + ". Refusing to write "
                             "provenance=MEASURED. Pass --allow-constant-power "
                             "to record it as a known-degraded trace.")
        print("WARNING: " + message, file=sys.stderr)

    per_run = [r.to_dict(idle_w) for r in runs]
    fields = ("j_per_token_total", "j_per_token_dynamic", "tokens_per_sec",
              "mean_power_w", "peak_power_w", "decode_s", "prefill_s",
              "decode_energy_j", "dynamic_energy_j")
    aggregates = {k: ci95([d[k] for d in per_run]) for k in fields}
    aggregates["tokens"] = args.tokens
    aggregates["runs"] = len(runs)

    total_tokens = sum(r.tokens for r in runs)
    artefact = {
        "experiment": f"gpu_energy_{slug}",
        "provenance": "MEASURED",
        "provenance_note": (
            "power.draw sampled from the GPU's own sensor while the GPU decoded "
            "tokens; energy obtained by trapezoid integration over a "
            "perf_counter window closed by torch.cuda.synchronize(). Nothing here "
            "is a model of a GPU."),
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": {
            "name": inventory.get("name"),
            "slug": slug,
            "driver_version": inventory.get("driver_version"),
            "power_limit_w": inventory.get("power_limit_w"),
            "power_min_limit_w": inventory.get("power_min_limit_w"),
            "power_max_limit_w": inventory.get("power_max_limit_w"),
            "vram_gib": inventory.get("vram_gib"),
            "looks_laptop": inventory.get("looks_laptop"),
            "competing_processes": inventory.get("competing_processes"),
            # The cap is the number every J/token figure is conditioned on, so
            # its absence is recorded with a reason rather than as a bare null.
            # Driver 615.78.08 on this laptop answers power.min_limit and
            # power.max_limit but not power.limit, which is exactly the case a
            # reader would otherwise read as "the script forgot to ask".
            "power_limit_w_source": (
                "nvidia-smi power.limit" if inventory.get("power_limit_w")
                else "unavailable: the driver answers power.min_limit/"
                     "power.max_limit but not power.limit, so the cap is "
                     "unknown; J/token here is only comparable with runs on the "
                     "same laptop under the same power profile"),
            "note": ("a laptop part has a smaller cap and shares the die with "
                     "the display; compare J/token only against runs with the "
                     "same power_limit_w"),
        },
        "host": env,
        "dtype_selection": {
            "requested": args.dtype,
            "chosen": dtype_choice,
            "free_vram_gib": round(free_gib, 3),
            "estimated_params": n_params,
            "estimates": dtype_table,
            "note": ("fp32 is preferred because the published baseline is fp32; "
                     "a fp16 run is a different measurement, not a faster one"),
        },
        "model": fingerprint,
        "prompt": {"text": PROMPT,
                   "n_tokens": int(ids.shape[1]),
                   "token_ids_sha256": hashlib.sha256(
                       ids.detach().cpu().numpy().tobytes()).hexdigest()},
        "protocol": {
            "decoding": "greedy (argmax), no sampling, temperature not used",
            "batch": 1,
            "tokens_per_run": args.tokens,
            "runs": len(runs),
            "warmup_tokens": produced,
            "idle_seconds": args.idle_seconds,
            "settle_seconds": SETTLE_SECONDS,
            "sampling_interval_ms": args.interval_ms,
            "energy_window": "decode only; prefill is reported separately",
            "integration": "trapezoid over perf_counter timestamps",
            "ci": "two-sided 95%, t distribution, df = n-1",
            "idle_source": "after_load",
            "total_tokens_measured": total_tokens,
        },
        "power_sampler": {
            "backend": sampler.backend,
            "error": sampler.error,
            "health": health,
            "constant_power": health["constant_power"],
            "allowed_constant_power": args.allow_constant_power,
            "throttle": throttle,
        },
        "battery": battery,
        "idle": {"before_load": idle_before, "after_load": idle_after},
        "runs": per_run,
        "aggregate": aggregates,
        "sanity_checks": {
            "tokens_exact": all(r["tokens"] == args.tokens for r in per_run),
            "sample_rate_ok": (health["median_period_ms"] is not None
                               and health["median_period_ms"]
                               <= 2.0 * args.interval_ms),
            "idle_below_load": idle_w < aggregates["mean_power_w"]["mean"]
            if aggregates["mean_power_w"]["mean"] is not None else None,
            "on_ac": None if battery is None else battery.get("on_ac"),
            "clock_stable": (None if throttle.get("throttled") is None
                             else not throttle["throttled"]),
            # Use the ceiling the driver does report when the operating cap is
            # missing: peak above the maximum possible cap means the profile is
            # boosting beyond what the query says, which is worth knowing.
            "stayed_under_cap": (
                None if not (inventory.get("power_limit_w")
                             or inventory.get("power_max_limit_w"))
                else aggregates["peak_power_w"]["mean"] <=
                1.02 * (inventory.get("power_limit_w")
                        or inventory["power_max_limit_w"])),
        },
    }

    out_path.write_text(json.dumps(artefact, indent=2, default=float))
    print(f"\nwrote {out_path}")
    print(f"j_per_token_total = {aggregates['j_per_token_total']['mean']:.4f} "
          f"J  CI95 {aggregates['j_per_token_total']['ci95']}")
    print(f"j_per_token_dynamic = {aggregates['j_per_token_dynamic']['mean']:.4f} "
          f"J  CI95 {aggregates['j_per_token_dynamic']['ci95']}")
    print(f"tokens_per_sec = {aggregates['tokens_per_sec']['mean']:.2f}")
    if throttle.get("throttled"):
        print(f"WARNING: SM clock fell {throttle['clock_drop_fraction'] * 100:.0f}% "
              f"during the run — the card throttled; see power_sampler.throttle",
              file=sys.stderr)
    return 0


#: Kept as an alias so `measure_gpu_energy._estimate_params` still resolves for
#: anyone (or any test) that used the old private name. The single
#: implementation is `bench_env.estimate_params`.
_estimate_params = bench_env.estimate_params


if __name__ == "__main__":
    raise SystemExit(main())
