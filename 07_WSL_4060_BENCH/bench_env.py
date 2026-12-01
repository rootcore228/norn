"""Environment discovery for the GPU benchmark folder — no third-party imports.

Everything in this module is stdlib only, on purpose: it has to answer questions
*before* numpy and torch exist, because those are exactly the two things NixOS
breaks and the launcher has to repair.

WHY THIS FILE EXISTS
--------------------
The folder was written for one machine: Windows + WSL2 + RTX 4060, where
``nvidia-smi`` is on PATH and ``power.draw`` is a Windows-driver call. The
machine it now has to run on is a NixOS laptop with an RTX 5060 Laptop GPU.
Three things differ, and each one breaks the old launcher in a way that looks
like a different bug:

1. **NixOS has no ``/usr/lib``.** manylinux wheels for numpy/scipy/torch cannot
   find ``libstdc++.so.6``/``libgcc_s.so.1``, so ``import numpy`` fails with an
   ImportError that mentions numpy and has nothing to do with numpy. The fix is
   to put the C++ runtime from the Nix store on ``LD_LIBRARY_PATH``, and the only
   portable way to find it is to ask the compiler:
   ``cc -print-file-name=libstdc++.so.6``. ``nixos_loader_dirs()`` does that.
2. **``nvidia-smi`` is not necessarily on PATH** on NixOS. It lives in
   ``/run/opengl-driver/bin`` (system) or in a profile. ``find_nvidia_smi()``
   searches the places it actually is, and the error message names the NixOS
   option to enable rather than saying "install the NVIDIA driver", which on
   NixOS is wrong advice.
3. **A laptop is not a desktop.** The power cap is 42 W, not 115 W; the display
   and the compositor run on the same GPU and sit in the idle baseline; the card
   throttles; and on battery the cap is different again. ``gpu_inventory()``,
   ``battery_state()`` and ``clock_drop()`` record what the measurement needs in
   order to be interpretable later.

Nothing here guesses a physics number. It reports what the machine says, and
returns ``None`` plus a reason when the machine will not say.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from pathlib import Path

#: Where ``nvidia-smi`` actually lives on the systems this folder targets,
#: in priority order. ``PATH`` is searched first, so this list only matters
#: when the user's PATH is missing the driver — which is the normal case on
#: NixOS, where the driver is exposed through ``/run/opengl-driver``.
SMI_CANDIDATES = (
    "/run/opengl-driver/bin/nvidia-smi",
    "/run/current-system/sw/bin/nvidia-smi",
    "/usr/bin/nvidia-smi",
    "/usr/local/bin/nvidia-smi",
    "/opt/nvidia/bin/nvidia-smi",
)

#: CUDA wheel indexes tried in order by the launcher. ``cu130`` is first because
#: Blackwell (RTX 50-series, compute capability 12.0) needs sm_120, which the
#: cu126/cu128 builds either lack or only include experimentally. Trying newest
#: first and falling back is cheaper than parsing the driver string.
PYTORCH_INDEXES = (
    "https://download.pytorch.org/whl/cu130",
    "https://download.pytorch.org/whl/cu128",
    "https://download.pytorch.org/whl/cu126",
)


# --------------------------------------------------------------------------- #
# Operating system
# --------------------------------------------------------------------------- #
def is_nixos() -> bool:
    return Path("/etc/NIXOS").exists()


def is_wsl() -> bool:
    return "microsoft" in platform.release().lower() or bool(
        os.environ.get("WSL_DISTRO_NAME"))


def os_label() -> str:
    if is_wsl():
        return "WSL2"
    if is_nixos():
        return "NixOS"
    try:
        text = Path("/etc/os-release").read_text()
        for line in text.splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip().strip('"') or "Linux"
    except OSError:
        pass
    return platform.system() or "unknown"


# --------------------------------------------------------------------------- #
# The NixOS loader problem
# --------------------------------------------------------------------------- #
def _dir_of_library(filename: str) -> str | None:
    """Ask the compiler where a shared library lives, without importing it.

    ``cc -print-file-name=libstdc++.so.6`` prints either an absolute path (the
    library exists in the compiler's sysroot) or the bare filename (it does not,
    in which case it must not be added to the loader path — a non-existent entry
    is harmless but a *relative* one makes the loader search the CWD).
    """
    for compiler in ("cc", "gcc", "clang"):
        exe = shutil.which(compiler)
        if exe is None:
            continue
        try:
            out = subprocess.run([exe, f"-print-file-name={filename}"],
                                 capture_output=True, text=True, timeout=15,
                                 check=False)
        except (OSError, subprocess.SubprocessError):
            continue
        value = out.stdout.strip()
        if value and os.path.isabs(value) and Path(value).is_file():
            return str(Path(value).parent)
    return None


#: Libraries the manylinux wheels in this folder link against that NixOS does
#: not expose in ``/usr/lib``. ``libstdc++``/``libgcc_s`` come from the compiler;
#: these three are found in the store. The list is short on purpose — every
#: entry is a library an actual import failed on, on this machine, not a guess.
STORE_LIBRARIES = ("libz.so.1", "libgfortran.so.5", "libopenblas.so.0")

_LOADER_CACHE: list[str] | None = None


def _store_library_dir(filename: str) -> str | None:
    """First ``/nix/store/*/lib/<filename>``, or ``None``.

    A store scan of this machine takes ~0.4 s per name. That is acceptable once
    per process and unacceptable per subprocess call, which is why the result is
    cached in ``_LOADER_CACHE``.
    """
    import glob
    hits = sorted(glob.glob(f"/nix/store/*/lib/{filename}"))
    if not hits:
        return None
    return str(Path(hits[0]).parent)


def nixos_loader_dirs() -> list[str]:
    """Directories that must be on ``LD_LIBRARY_PATH`` for manylinux wheels.

    Only returns entries that exist. On a normal distribution every library is in
    ``/usr/lib`` and the list comes back empty, so the caller can prepend it
    unconditionally.

    Why more than the C++ runtime: the repo's own ``05_CODE/env.sh`` already had
    to pin ``zlib``, ``gfortran`` and ``openblas`` for the same reason. Measured
    on this machine: without them ``import numpy`` fails on ``libz.so.1`` even
    after ``libstdc++`` is fixed, and ``import scipy`` needs the gfortran runtime.
    """
    global _LOADER_CACHE
    if _LOADER_CACHE is not None:
        return list(_LOADER_CACHE)

    dirs: list[str] = []
    for name in ("libstdc++.so.6", "libgcc_s.so.1"):
        found = _dir_of_library(name)
        if found and found not in dirs:
            dirs.append(found)
    if is_nixos():
        for name in STORE_LIBRARIES:
            found = _store_library_dir(name)
            if found and found not in dirs:
                dirs.append(found)
    _LOADER_CACHE = dirs
    return list(dirs)


def loader_path_env() -> str:
    """``d`` and ``e`` are the Nix store directories, or '' when not needed."""
    dirs = nixos_loader_dirs()
    if not dirs:
        return ""
    extra = os.pathsep.join(dirs)
    current = os.environ.get("LD_LIBRARY_PATH", "")
    return extra if not current else extra + os.pathsep + current


def binary_import_works(executable: str, module: str = "numpy") -> bool:
    """``True`` iff ``executable -c 'import module'`` succeeds.

    The launcher uses this instead of trusting the install: a wheel that
    installed cleanly and then cannot be imported is the NixOS failure mode, and
    the only reliable test of the loader path is to import something from it.
    """
    try:
        out = subprocess.run([executable, "-c", f"import {module}"],
                             capture_output=True, text=True, timeout=120,
                             check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0


# --------------------------------------------------------------------------- #
# nvidia-smi
# --------------------------------------------------------------------------- #
def find_nvidia_smi() -> str | None:
    exe = shutil.which("nvidia-smi")
    if exe:
        return exe
    for candidate in SMI_CANDIDATES:
        if Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def driver_hint() -> str:
    """What to do when ``nvidia-smi`` is missing — per OS, not generic advice."""
    if is_nixos():
        return (
            "On NixOS the driver is not a package you install by hand and it is "
            "not on PATH by default.\n"
            "  configuration.nix:\n"
            "    hardware.graphics.enable = true;\n"
            "    hardware.nvidia = { modesetting.enable = true;\n"
            "                         open = true;  # Turing+ / open kernel modules\n"
            "                         powerManagement.enable = true; };\n"
            "    services.xserver.videoDrivers = [ \"nvidia\" ];\n"
            "  then: sudo nixos-rebuild switch  and reboot.\n"
            "Also make sure the GPU is not in a VM without PCIe passthrough: "
            "/dev/nvidia0 must exist after reboot.")
    if is_wsl():
        return ("Install the Windows NVIDIA driver (>= 545) and reboot Windows. "
                "Do NOT install a Linux display driver inside WSL.")
    return ("Install the NVIDIA proprietary driver for your distribution and "
            "reboot; /dev/nvidia0 must exist.")


def smi_query(fields: str, smi: str | None = None,
              index: int = 0) -> str | None:
    exe = smi or find_nvidia_smi()
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    lines = [ln for ln in out.stdout.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    return lines[index] if index < len(lines) else lines[0]


def _num(text: str | None) -> float | None:
    """Parse one CSV cell; ``[N/A]`` and rubbish become ``None``, never 0.0.

    Zero is a legal power reading on an idle GPU, so a missing sensor must not
    share a value with a real measurement.
    """
    if text is None:
        return None
    try:
        return float(text.strip())
    except ValueError:
        return None


def gpu_inventory(index: int = 0) -> dict:
    """What the machine says about its GPU, including every field that may be N/A.

    The laptop fields are the point. ``power_limit_w`` on the machine this was
    retargeted for is 42 W, and a reader who assumes 115 W (desktop 4060) will
    misread every joule-per-token figure by ~2.7x. So the cap is recorded, not
    assumed.
    """
    smi = find_nvidia_smi()
    info: dict = {
        "nvidia_smi": smi,
        "os": os_label(),
        "is_nixos": is_nixos(),
        "is_wsl": is_wsl(),
        "hostname": platform.node(),
    }
    if smi is None:
        info["error"] = "nvidia-smi not found"
        info["hint"] = driver_hint()
        return info
    fields = ("name,driver_version,memory.total,power.draw,power.limit,"
              "power.min_limit,power.max_limit,clocks.current.graphics,"
              "temperature.gpu")
    row = smi_query(fields, smi, index)
    if row is None:
        info["error"] = "nvidia-smi cannot query the GPU"
        info["hint"] = driver_hint()
        return info
    parts = [p.strip() for p in row.split(",")]
    keys = ("name", "driver_version", "memory_total_mib", "power_draw_w",
            "power_limit_w", "power_min_limit_w", "power_max_limit_w",
            "clock_mhz", "temperature_c")
    for key, value in zip(keys, parts):
        if key in ("name", "driver_version"):
            info[key] = value
        else:
            info[key] = _num(value)
    info["looks_laptop"] = looks_like_laptop(info.get("name") or "")
    info["vram_gib"] = (round(info["memory_total_mib"] / 1024.0, 2)
                        if info.get("memory_total_mib") else None)
    info["power_readable"] = info.get("power_draw_w") is not None
    info["competing_processes"] = gpu_processes(smi, index)
    return info


def gpu_processes(smi: str | None = None, index: int = 0) -> list[dict]:
    """Processes holding the GPU. On a laptop these are the desktop.

    The compositor and the browser keep ~700 MiB resident and cost a few watts
    at idle. That does not invalidate the measurement (idle is subtracted) but it
    does move the dynamic term, so it is recorded rather than hidden.
    """
    exe = smi or find_nvidia_smi()
    if exe is None:
        return []
    try:
        out = subprocess.run(
            [exe, "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, check=False)
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for line in out.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        pid = _num(parts[0])
        rows.append({"pid": int(pid) if pid is not None else None,
                     "process": parts[1], "used_mib": _num(parts[2])})
    return rows


def looks_like_laptop(name: str) -> bool:
    return bool(re.search(r"laptop|mobile|max-q|maxq", name, re.IGNORECASE))


def device_slug(name: str) -> str:
    """``NVIDIA GeForce RTX 5060 Laptop GPU`` -> ``rtx_5060_laptop`` (for filenames).

    The artefact name has to say which GPU produced it, because the same script
    on two cards produces two different physical measurements and the old fixed
    name ``gpu_rtx4060_energy.json`` could only ever describe one of them.
    """
    text = name.replace("NVIDIA", "").replace("GeForce", "")
    text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()
    text = re.sub(r"_+", "_", text)
    return text or "gpu"


# --------------------------------------------------------------------------- #
# Battery and throttling — laptop-only confounders
# --------------------------------------------------------------------------- #
def battery_state() -> dict | None:
    """AC/battery state if the machine is a laptop, else ``None``.

    On battery the GPU power limit is usually cut, which changes J/token by more
    than any effect this benchmark is trying to measure. Recording the state is
    cheaper than discovering the confound in review.
    """
    base = Path("/sys/class/power_supply")
    if not base.is_dir():
        return None
    batteries, mains = [], []
    for entry in sorted(base.iterdir()):
        try:
            kind = (entry / "type").read_text().strip()
        except OSError:
            continue
        if kind == "Battery":
            batteries.append({
                "name": entry.name,
                "status": _read_text(entry / "status"),
                "capacity_percent": _num(_read_text(entry / "capacity")),
            })
        elif kind == "Mains":
            mains.append({
                "name": entry.name,
                "online": _read_text(entry / "online"),
            })
    if not batteries:
        return None
    on_ac = any(m.get("online") == "1" for m in mains) if mains else None
    return {"batteries": batteries, "mains": mains, "on_ac": on_ac}


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def clock_drop(samples) -> dict:
    """How much the SM clock fell during the run, from the sampler's own samples.

    A laptop card at 42 W will thermally throttle on a 512-token loop; if it
    does, every run after the first measures a slower card. This reports the
    fact instead of averaging it away, and the artefact carries it so a later
    reader can decide whether to trust the run.
    """
    clocks = [s.clock_mhz for s in samples if getattr(s, "clock_mhz", None)]
    if len(clocks) < 2:
        return {"n_clock_samples": len(clocks), "clock_drop_fraction": None,
                "throttled": None}
    peak = max(clocks)
    last_third = clocks[len(clocks) * 2 // 3:]
    tail = sum(last_third) / len(last_third) if last_third else peak
    drop = (peak - tail) / peak if peak else 0.0
    return {"n_clock_samples": len(clocks),
            "clock_peak_mhz": round(peak, 1),
            "clock_tail_mean_mhz": round(tail, 1),
            "clock_drop_fraction": round(drop, 4),
            "throttled": bool(drop > 0.10)}


# --------------------------------------------------------------------------- #
# Will the model fit?
# --------------------------------------------------------------------------- #
#: Rough bytes per parameter for the forward pass, above the weights: attention
#: activations and the logits tensor dominate, and both scale with context. The
#: constant was fitted against the only two data points available (0.5B/fp32 and
#: 0.5B/fp16 on 8 GiB), so it is a guard rail, not a model.
_ACTIVATION_BYTES = 900 * 1024 * 1024


def vram_need_gib(n_parameters: int, dtype: str,
                  context: int = 512) -> dict:
    """Estimate VRAM for one forward pass, with the dtype table spelled out.

    Deliberately pessimistic: the sweep also holds one module's reconstruction
    (largest FFN tensor) on top of the weights, and the allocator fragments. A
    guard rail that occasionally refuses a run that would have fitted is better
    than an OOM forty minutes in — the OOM kills the process with exit 137 and
    no artefact.
    """
    bytes_per_param = {"fp32": 4.0, "fp16": 2.0, "bf16": 2.0}[dtype]
    weights = n_parameters * bytes_per_param
    mods_scale = context / 512.0
    scratch = _ACTIVATION_BYTES * mods_scale
    total = weights + scratch
    return {
        "weights_gib": round(weights / 1024**3, 3),
        "scratch_gib": round(scratch / 1024**3, 3),
        "total_gib": round(total / 1024**3, 3),
    }


def estimate_params(cfg) -> int:
    """Parameter count from a model config, without downloading the weights.

    Close enough for a VRAM guard rail; the FFN term dominates. Every Qwen/Llama
    config carries the fields used here.

    Lives in this module because two scripts needed it and only one had it:
    `sweep_5bit_optimal.py --dtype auto` called `_estimate_params`, which existed
    only in `measure_gpu_energy.py`, and died with NameError six minutes into a
    run — after the model had loaded. One definition, imported by both, is the
    fix; a copy in each file would drift.
    """
    vocab = int(getattr(cfg, "vocab_size", 150000))
    d = int(getattr(cfg, "hidden_size", 1024))
    layers = int(getattr(cfg, "num_hidden_layers", 24))
    ffn = int(getattr(cfg, "intermediate_size", 4 * d))
    heads = int(getattr(cfg, "num_attention_heads", 16))
    kv_heads = int(getattr(cfg, "num_key_value_heads", heads))
    head_dim = d // max(heads, 1)
    tie = bool(getattr(cfg, "tie_word_embeddings", False))
    embed = vocab * d * (1 if tie else 2)
    per_layer = (d * heads * head_dim * 3          # q, k, v projections
                 + d * kv_heads * head_dim * 2     # k, v when GQA
                 + d * d                           # o_proj
                 + 3 * d * ffn)                    # gate, up, down
    return int(embed + layers * per_layer)


def pick_dtype(n_parameters: int, free_gib: float,
               context: int = 512) -> tuple[str, dict]:
    """Cheapest-to-largest precision that fits, preferring fp32 (comparability).

    fp32 is preferred because the published numbers in ``a_formats.json`` are
    fp32, so a fp32 run is directly comparable. Only when fp32 does not fit does
    it fall back to fp16 — and the caller records which happened, because a fp16
    baseline is a different measurement, not a faster one.
    """
    tried = {}
    for dtype in ("fp32", "fp16"):
        need = vram_need_gib(n_parameters, dtype, context)
        tried[dtype] = need
        if need["total_gib"] <= free_gib * 0.92:  # leave the allocator room
            return dtype, tried
    return "fp16", tried


PYTORCH_PROBE = r"""
import json, sys
try:
    import torch
except Exception as exc:
    print(json.dumps({"torch": None, "error": str(exc)})); sys.exit(1)
info = {"torch": torch.__version__, "cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available())}
if info["cuda_available"]:
    try:
        cap = torch.cuda.get_device_capability(0)
        info["capability"] = f"{cap[0]}.{cap[1]}"
        info["device_name"] = torch.cuda.get_device_name(0)
        info["torch_arch_list"] = list(torch.cuda.get_arch_list())
        a = torch.randn(64, 64, device="cuda", dtype=torch.float16)
        info["matmul_ok"] = bool(torch.isfinite(a @ a).all().item())
    except Exception as exc:
        info["error"] = f"cuda probe failed: {exc}"
print(json.dumps(info))
"""


def torch_probe(executable: str) -> dict:
    """Run a real matmul on the GPU and report what torch thinks it is.

    ``torch.cuda.is_available()`` returning True is not enough on a new
    architecture: a wheel without sm_120 can enumerate the device and then fail
    at the first kernel launch, or silently fall back to PTX with a warning. The
    matmul is the check that the toolchain actually works.
    """
    import json
    try:
        out = subprocess.run([executable, "-c", PYTORCH_PROBE],
                             capture_output=True, text=True, timeout=300,
                             check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"torch": None, "error": str(exc)}
    for line in reversed(out.stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                continue
    return {"torch": None,
            "error": (out.stderr or out.stdout or "no output").strip()[-500:]}


# --------------------------------------------------------------------------- #
# Shell entry point — the launcher asks, this answers
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ld-library-path", action="store_true",
                    help="print the LD_LIBRARY_PATH prefix, then exit")
    ap.add_argument("--inventory", action="store_true", help="print GPU JSON")
    ap.add_argument("--slug", metavar="GPU_NAME",
                    help="print the filename slug for a GPU name")
    ap.add_argument("--probe-torch", metavar="PYTHON",
                    help="run a real matmul in PYTHON and print JSON")
    ap.add_argument("--gpu-index", type=int, default=0)
    args = ap.parse_args(argv)

    if args.ld_library_path:
        print(loader_path_env())
        return 0
    if args.slug:
        print(device_slug(args.slug))
        return 0
    if args.probe_torch:
        print(json.dumps(torch_probe(args.probe_torch)))
        return 0
    print(json.dumps(gpu_inventory(args.gpu_index), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
