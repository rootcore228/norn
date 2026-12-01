"""Generate the frozen golden reference vectors.

Run:
    ./py tests/regression/golden/generate_golden.py            # write
    ./py tests/regression/golden/generate_golden.py --check    # verify unchanged

What is frozen and why
======================
`golden/*.npz` hold *inputs* (weights, activations, biases) and *expected
outputs* computed **by the oracle only** at generation time.  They are a
regression baseline: if any future change to the oracle, the quantiser, or a
backend alters these numbers, the diff is the signal.

Critically, the expected outputs are NOT taken from any implementation under
test — they are ``simulator.mathematical.reference`` float64 matmuls.  That is
what makes the baseline meaningful: it pins the *specification*, not the current
code.

The manifest records the SHA-256 of both this script and each .npz payload, plus
the seed and the oracle version string, so a stale or hand-edited golden file is
detectable.

File naming: each case is ``<name>.npz`` with arrays
    w        (N, K) float64
    x        (B, K) float64  (or (K,) for the 1-D case)
    bias     (N,) float64 or absent
    y_ref    output of the oracle for the *unquantised* layer
    y_q4_ref output after symmetric per-output-channel 4-bit quantisation of w
    y_q8_ref output after symmetric per-output-channel 8-bit quantisation of w
    codes_w4 (N, K) int32, scale_w4 (N,)
    codes_w8 (N, K) int32, scale_w8 (N,)
    codes_x4 (B, K) int32, scale_x4 scalar
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from norn.core.contracts import LayerShape, MatVecRequest  # noqa: E402
from simulator.mathematical.reference import (  # noqa: E402
    ReferenceBackend,
    affine_quantize_ref,
    exact_int_linear,
)

SEED = 20261113
GOLDEN_VERSION = "1"


# --------------------------------------------------------------------------- #
# Case definitions -- deliberately small so the files are portable and the
# numbers are human-checkable, deliberately varied so a regression shows up.
# --------------------------------------------------------------------------- #
def _cases() -> dict[str, dict[str, object]]:
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 0x601D]))
    cases: dict[str, dict[str, object]] = {}

    # 1. uniform, square, no bias
    cases["uniform_8x8"] = {
        "w": rng.uniform(-0.1, 0.1, size=(8, 8)),
        "x": rng.uniform(-1.0, 1.0, size=(3, 8)),
    }
    # 2. gaussian, non-square (transposition detector), with bias
    cases["gaussian_6x10_bias"] = {
        "w": rng.normal(0.0, 0.05, size=(6, 10)),
        "x": rng.normal(0.0, 1.0, size=(4, 10)),
        "bias": rng.normal(0.0, 0.01, size=6),
    }
    # 3. heavy tail (Student-t), realistic weight scale
    cases["heavy_tail_5x12"] = {
        "w": rng.standard_t(df=3, size=(5, 12)) * 0.02,
        "x": rng.standard_t(df=3, size=(2, 12)),
    }
    # 4. sparse: exact zeros, one dead row, one dead input
    w = rng.normal(0.0, 0.05, size=(7, 9))
    w[rng.random(w.shape) > 0.15] = 0.0
    w[0, :] = 0.0
    x = rng.normal(0.0, 1.0, size=(2, 9))
    x[:, 0] = 0.0
    cases["sparse_7x9"] = {"w": w, "x": x}
    # 5. low rank (rank 2)
    U = rng.normal(0.0, 0.05, size=(8, 2))
    V = rng.normal(0.0, 1.0, size=(6, 2))
    cases["lowrank_8x6"] = {"w": U @ V.T, "x": rng.normal(size=(3, 6))}
    # 6. orthogonal (norm-preserving)
    A = rng.normal(size=(6, 6))
    Q, R = np.linalg.qr(A)
    Q = Q * np.sign(np.diag(R))[None, :]
    cases["orthogonal_6x6"] = {"w": Q.T, "x": rng.normal(size=(2, 6))}
    # 7. single 1-D vector
    cases["single_vector_4x5"] = {
        "w": rng.uniform(-0.2, 0.2, size=(4, 5)),
        "x": rng.uniform(-1.0, 1.0, size=5),
    }
    # 8. all zeros (the degenerate scale case)
    cases["all_zero_4x4"] = {"w": np.zeros((4, 4)), "x": np.ones((2, 4))}
    # 9. exact quantisation boundaries at 4 bits
    qmax = 7
    scale = 0.05 / qmax
    m = np.arange(8) % 15 - 7
    cases["quant_boundary_3x8"] = {
        "w": np.vstack(
            [
                (m + 0.5) * scale,
                -(m + 0.5) * scale,
                np.full(8, 0.05),
            ]
        ),
        "x": np.ones((1, 8)),
    }
    # 10. larger tile, non-divisible by any plausible tile size (prime dims)
    cases["prime_13x17"] = {
        "w": rng.normal(0.0, 0.04, size=(13, 17)),
        "x": rng.normal(0.0, 1.0, size=(5, 17)),
    }
    return cases


def _build_case(name: str, payload: dict[str, object]) -> dict[str, np.ndarray]:
    w = np.asarray(payload["w"], dtype=np.float64)
    x = np.asarray(payload["x"], dtype=np.float64)
    bias = payload.get("bias")
    bias = None if bias is None else np.asarray(bias, dtype=np.float64)

    N, K = w.shape
    shape = LayerShape(name, N, K)
    ref = ReferenceBackend()
    ref.prepare(shape, w)
    x2 = x[None, :] if x.ndim == 1 else x
    y_ref = np.asarray(ref.linear(MatVecRequest(name, x=x2, bias=bias)), dtype=np.float64)

    out: dict[str, np.ndarray] = {"w": w, "x": x, "y_ref": y_ref}
    if bias is not None:
        out["bias"] = bias

    for bits in (4, 8):
        cw, sw = affine_quantize_ref(w, bits, axis=0)  # per-output-channel
        cx, sx = affine_quantize_ref(x2, bits, axis=None)  # per-tensor
        # WORKAROUND for oracle defect (see reports/verification_report.md V-001):
        # affine_quantize_ref(axis=0) returns scale of shape (N,1) but
        # exact_int_linear's per-N branch expects (N,).  Passing (N,1) silently
        # broadcasts to a rank-3 result.  We flatten and assert the flatten is a
        # no-op, so that when the oracle is fixed this keeps working unchanged.
        sw_v = np.asarray(sw, dtype=np.float64).reshape(-1)
        assert sw_v.size == N, f"per-channel scale has {sw_v.size} entries for N={N}"
        y_q = exact_int_linear(cx, cw, sx, sw_v, bias=bias)
        assert y_q.shape == y_ref.shape, (
            f"exact_int_linear returned {y_q.shape}, oracle linear gives {y_ref.shape}"
        )
        out[f"codes_w{bits}"] = cw
        out[f"scale_w{bits}"] = sw_v
        out[f"codes_x{bits}"] = cx
        out[f"scale_x{bits}"] = np.asarray(sx, dtype=np.float64)
        out[f"y_q{bits}_ref"] = y_q
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_npz_arrays(arrays: dict[str, np.ndarray]) -> str:
    """Stable hash over array names + dtype + shape + bytes (npz bytes are not stable)."""
    h = hashlib.sha256()
    for key in sorted(arrays):
        a = np.ascontiguousarray(arrays[key])
        h.update(key.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def generate() -> dict[str, object]:
    HERE.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "golden_version": GOLDEN_VERSION,
        "seed": SEED,
        "generator_script": "generate_golden.py",
        "generator_sha256": sha256_file(Path(__file__)),
        "oracle_module": "simulator.mathematical.reference",
        "oracle_sha256": sha256_file(REPO / "simulator" / "mathematical" / "reference.py"),
        "numpy_version": np.__version__,
        "cases": {},
    }
    for name, payload in _cases().items():
        arrays = _build_case(name, payload)
        path = HERE / f"{name}.npz"
        np.savez_compressed(path, **arrays)
        manifest["cases"][name] = {  # type: ignore[index]
            "file": path.name,
            "payload_sha256": sha256_npz_arrays(arrays),
            "arrays": {k: {"dtype": str(v.dtype), "shape": list(v.shape)} for k, v in arrays.items()},
        }
    (HERE / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def check() -> list[str]:
    """Return a list of human-readable inconsistencies (empty == all good)."""
    mpath = HERE / "MANIFEST.json"
    if not mpath.exists():
        return ["MANIFEST.json is missing; run generate_golden.py"]
    manifest = json.loads(mpath.read_text())
    problems: list[str] = []
    if manifest.get("generator_sha256") != sha256_file(Path(__file__)):
        problems.append("generator script changed since the golden data was frozen")
    if manifest.get("oracle_sha256") != sha256_file(REPO / "simulator" / "mathematical" / "reference.py"):
        problems.append("oracle changed since golden data was frozen (regenerate deliberately)")
    for name, spec in manifest.get("cases", {}).items():
        p = HERE / spec["file"]
        if not p.exists():
            problems.append(f"{name}: file {p.name} missing")
            continue
        with np.load(p) as data:
            arrays = {k: data[k] for k in data.files}
        got = sha256_npz_arrays(arrays)
        if got != spec["payload_sha256"]:
            problems.append(f"{name}: payload hash {got[:12]} != manifest {spec['payload_sha256'][:12]}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="verify existing files, do not write")
    args = ap.parse_args(argv)
    if args.check:
        problems = check()
        if problems:
            print("\n".join(problems))
            return 1
        print("golden data OK")
        return 0
    manifest = generate()
    print(f"wrote {len(manifest['cases'])} golden cases to {HERE}")  # type: ignore[arg-type]
    print(f"generator sha256 {manifest['generator_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
