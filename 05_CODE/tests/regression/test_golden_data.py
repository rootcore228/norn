"""Regression against the frozen golden vectors.

These tests compare the *oracle* to the frozen data, which is a tautology today
but a tripwire tomorrow: if anyone edits `simulator/mathematical/reference.py`,
the quantiser semantics, or the rounding policy, these numbers move and the
diff names the case.

They also check the frozen data is internally consistent (codes in range, scale
reconstructs the tensor within the quantisation step) which catches a corrupted
or hand-edited .npz.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from norn.core.contracts import LayerShape, MatVecRequest
from simulator.mathematical.reference import ReferenceBackend

GOLDEN = Path(__file__).resolve().parent / "golden"


def _manifest() -> dict:
    p = GOLDEN / "MANIFEST.json"
    if not p.exists():
        pytest.skip("golden/MANIFEST.json missing; run golden/generate_golden.py")
    return json.loads(p.read_text())


def _case_names() -> list[str]:
    try:
        return sorted(_manifest()["cases"])
    except Exception:
        return []


pytestmark = pytest.mark.skipif(
    not (GOLDEN / "MANIFEST.json").exists(),
    reason="golden data not generated (run tests/regression/golden/generate_golden.py)",
)


def test_manifest_records_generator_and_oracle_hashes() -> None:
    m = _manifest()
    assert m["seed"] == 20261113
    assert len(m["generator_sha256"]) == 64
    assert len(m["oracle_sha256"]) == 64
    assert m["cases"], "manifest lists no cases"


def test_golden_payload_hashes_match_manifest() -> None:
    """A hand-edited or silently re-saved .npz changes its array hash."""
    from tests.regression.golden.generate_golden import sha256_npz_arrays

    m = _manifest()
    for name, spec in m["cases"].items():
        with np.load(GOLDEN / spec["file"]) as data:
            arrays = {k: data[k] for k in data.files}
        assert sha256_npz_arrays(arrays) == spec["payload_sha256"], (
            f"golden case {name} payload changed since it was frozen"
        )


@pytest.mark.parametrize("name", _case_names())
def test_oracle_reproduces_frozen_float_output(name: str) -> None:
    m = _manifest()
    with np.load(GOLDEN / m["cases"][name]["file"]) as d:
        w, x, y_ref = d["w"], d["x"], d["y_ref"]
        bias = d["bias"] if "bias" in d.files else None
    shape = LayerShape(name, w.shape[0], w.shape[1])
    ref = ReferenceBackend()
    ref.prepare(shape, w)
    x2 = x[None, :] if x.ndim == 1 else x
    got = ref.linear(MatVecRequest(name, x=x2, bias=bias))
    np.testing.assert_array_equal(
        got,
        y_ref,
        err_msg=f"oracle output for golden case {name} moved; the golden baseline is stale",
    )


@pytest.mark.parametrize("name", _case_names())
def test_frozen_codes_are_in_range_and_reconstruct(name: str) -> None:
    """Every frozen code must be inside its declared symmetric range, and
    ``code * scale`` must reconstruct the source within one quantisation step."""
    m = _manifest()
    with np.load(GOLDEN / m["cases"][name]["file"]) as d:
        data = {k: d[k] for k in d.files}
    w, x = data["w"], data["x"]
    x2 = x[None, :] if x.ndim == 1 else x
    for bits in (4, 8):
        qmax = 2 ** (bits - 1) - 1
        cw, sw = data[f"codes_w{bits}"], data[f"scale_w{bits}"]
        cx, sx = data[f"codes_x{bits}"], data[f"scale_x{bits}"]
        assert cw.max() <= qmax and cw.min() >= -qmax, f"{name}: weight codes out of {bits}-bit range"
        assert cx.max() <= qmax and cx.min() >= -qmax, f"{name}: act codes out of {bits}-bit range"
        assert np.all(sw > 0), f"{name}: non-positive weight scale"
        assert float(np.asarray(sx)) > 0, f"{name}: non-positive activation scale"
        # reconstruction error must be at most half a step per element
        rec_w = cw.astype(np.float64) * sw.reshape(-1, 1)
        rec_x = cx.astype(np.float64) * float(np.asarray(sx))
        assert np.all(np.abs(rec_w - w) <= sw.reshape(-1, 1) / 2 + 1e-15), (
            f"{name}: {bits}-bit weight reconstruction exceeds half a step"
        )
        assert np.all(np.abs(rec_x - x2) <= float(np.asarray(sx)) / 2 + 1e-15), (
            f"{name}: {bits}-bit activation reconstruction exceeds half a step"
        )


@pytest.mark.parametrize("name", _case_names())
def test_quantised_reference_output_is_frozen(name: str) -> None:
    """Recompute the integer-quantised oracle output and compare to the freeze."""
    from simulator.mathematical.reference import exact_int_linear

    m = _manifest()
    with np.load(GOLDEN / m["cases"][name]["file"]) as d:
        data = {k: d[k] for k in d.files}
    bias = data.get("bias")
    for bits in (4, 8):
        y = exact_int_linear(
            data[f"codes_x{bits}"],
            data[f"codes_w{bits}"],
            data[f"scale_x{bits}"],
            data[f"scale_w{bits}"],
            bias=bias,
        )
        np.testing.assert_array_equal(
            y, data[f"y_q{bits}_ref"], err_msg=f"{name}: {bits}-bit quantised oracle output moved"
        )


def test_golden_files_are_portable_npz() -> None:
    """Guard against someone committing a .npy renamed to .npz or a pickle."""
    m = _manifest()
    for name, spec in m["cases"].items():
        p = GOLDEN / spec["file"]
        assert p.read_bytes()[:2] == b"PK", f"{name}: not a zip/npz file"
        with np.load(p, allow_pickle=False) as d:
            assert d.files, f"{name}: empty npz"


def test_golden_cases_cover_the_required_families() -> None:
    """The baseline is only useful if it is varied; assert the coverage explicitly."""
    names = set(_case_names())
    required_fragments = {
        "uniform": "uniform",
        "gaussian": "gaussian",
        "heavy_tail": "heavy_tail",
        "sparse": "sparse",
        "lowrank": "lowrank",
        "orthogonal": "orthogonal",
        "single_vector": "single_vector",
        "all_zero": "all_zero",
        "quant_boundary": "quant_boundary",
        "non_divisible": "prime",
    }
    missing = [k for k, frag in required_fragments.items() if not any(frag in n for n in names)]
    assert not missing, f"golden baseline is missing workload families: {missing}"
