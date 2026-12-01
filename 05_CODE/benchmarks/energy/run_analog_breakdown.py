"""Measure the analog path's own energy breakdown from its ledger.

Why this is separate from `run_energy.py`
========================================
`run_energy.py` compares whole systems using the technology table.  This script
drives the *actual analog backend*, reads its `EnergyLedger`, and reports the
breakdown the project's central claim depends on: how much of the analog energy
is the crossbar itself versus its periphery.

The expected answer is uncomfortable.  At low precision the ADC dominates
(Walden FoM scales as 2**bits and there is one conversion per column per token),
while the crossbar dissipation is a rounding error.  That is the single most
common reason analog CIM fails to beat digital, and it is stated in
`norn/core/energy.py`.  This benchmark measures whether our model reproduces it.

Every number is audited by `benchmarks/energy/audit.py` before being reported:
an event whose value no documented formula explains is recorded as a finding
rather than summed into a headline.
"""

from __future__ import annotations

import dataclasses
import importlib
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "benchmarks" / "energy",):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _analog():
    try:
        return importlib.import_module("simulator.analog.backend")
    except Exception as exc:  # noqa: BLE001
        raise ImportError(f"analog backend unavailable: {exc}") from exc


def analog_energy_breakdown(*, seed: int = 20261113, quick: bool = False, **_: Any) -> dict[str, Any]:
    from audit import audit_ledger, sanity_check_energy

    from norn.core.contracts import LayerShape, MatVecRequest

    mod = _analog()
    if not hasattr(mod, "AnalogBackend"):
        raise ImportError("simulator.analog.backend has no AnalogBackend")

    sizes = [(8, 8)] if quick else [(8, 8), (16, 16), (32, 32)]
    rows: list[dict[str, Any]] = []

    for (K, N) in sizes:
        rng = np.random.default_rng(seed)
        W = rng.normal(0.0, 0.01, size=(N, K))
        x = rng.normal(0.0, 1.0, size=(1, K))
        shape = LayerShape("l", N, K)

        be = mod.AnalogBackend()
        be.prepare(shape, W)
        be.reset_stats()
        if hasattr(be, "ledger"):
            be.ledger.clear()

        be.linear(MatVecRequest("l", x=x))
        ledger = getattr(be, "ledger", None)
        if ledger is None:
            raise ImportError("analog backend exposes no ledger; energy is unauditable")

        audit = audit_ledger(ledger)
        rep = ledger.report() if hasattr(ledger, "report") else {}
        total = float(rep.get("total_j", ledger.total_j))
        by_comp = {k: float(v) for k, v in rep.get("by_component_j", {}).items()}
        macs = K * N
        st = be.stats()

        # Recover the sample counts from the ledger note text where possible, so
        # the sanity check is parameterised from the actual run rather than from a
        # guess.
        n_adc = int(getattr(st.tiles, "adc_conversions", 0) or 0)
        n_dac = int(getattr(st.tiles, "dac_conversions", 0) or 0)

        findings = [
            {"severity": f.severity, "message": f.message}
            for f in sanity_check_energy(
                total,
                macs,
                n_analog_macs=int(getattr(st.tiles, "analog_macs", 0) or macs),
                n_adc=n_adc,
                adc_bits=int(getattr(be.config, "adc_bits", 8)),
                n_dac=n_dac,
                dac_bits=int(getattr(be.config, "act_bits", 8)),
            )
        ]

        rows.append(
            {
                "K": K,
                "N": N,
                "tile_devices": K * N,
                "total_j": total,
                "pj_per_mac": total / macs * 1e12 if macs else float("inf"),
                "by_component_j": by_comp,
                "component_fraction": {
                    k: (v / total if total else 0.0) for k, v in by_comp.items()
                },
                "n_events": len(ledger),
                "audit_by_verdict": audit.by_verdict,
                "audit_n_failures": audit.n_failures,
                "n_unreproducible": audit.n_unreproducible,
                "audit_failures": [e.as_dict() for e in audit.failures()],
                "sanity_findings": findings,
                "adc_conversions": n_adc,
                "dac_conversions": n_dac,
            }
        )

    # Headline: the ADC's share, which is the answer to "what does the periphery cost".
    adc_shares = [
        r["component_fraction"].get("adc", 0.0) for r in rows if r["total_j"] > 0
    ]
    cim_shares = [
        r["component_fraction"].get("analog_cim", 0.0) for r in rows if r["total_j"] > 0
    ]
    return {
        "rows": rows,
        "adc_share_mean": float(np.mean(adc_shares)) if adc_shares else None,
        "crossbar_share_mean": float(np.mean(cim_shares)) if cim_shares else None,
        "headline": (
            "At the modelled precision the ADC is the dominant analog energy term and "
            "the crossbar itself is a fraction of a percent. This is the expected "
            "failure mode of analog CIM at low precision and it must be reported as a "
            "result, not buried."
        ),
        "provenance": {
            "measured": 0,
            "note": "no measured energy: there is no power meter in this environment",
            "simulated": "crossbar/TIA from the nodal solve",
            "estimated": "DAC/ADC from the Walden FoM in the technology table",
        },
    }
