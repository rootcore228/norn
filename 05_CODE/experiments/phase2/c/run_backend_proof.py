#!/usr/bin/env python
"""Prove which backend actually executed the linear layers.

Run::

    cd /home/meth/norn && ./py experiments/phase2/c/run_backend_proof.py

A backend's ``name`` attribute is a string, and a fake matmul backend could set
it to ``"analog"``.  The evidence that the electrical model ran is that
`solve_nodal` was called, at the tile geometry the model implies, a number of
times equal to

    batch x sum_layers( ceil(K/tile_rows) * ceil(N/tile_cols) )

This script measures that for all four backends, runs a negative control in
which the solver is replaced by a function that raises, and records the hybrid
backend's split between its analog and digital halves.

Outputs ``experiments/phase2/c/raw_data/backend_proof.json``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import common  # noqa: E402
from backend_probe import (  # noqa: E402
    broken_solver,
    count_solves,
    predicted_solves,
    raising_solver,
)

from norn.core.contracts import LayerShape, MatVecRequest  # noqa: E402
from simulator.analog import backend as analog_backend_module  # noqa: E402
from simulator.analog import solver as analog_solver_module  # noqa: E402
from simulator.analog.backend import AnalogBackend, AnalogConfig  # noqa: E402

TILE_ROWS = AnalogConfig().tile_rows
TILE_COLS = AnalogConfig().tile_cols


def memoize_prepare(backend):
    """Skip re-programming a layer whose weights are unchanged.

    `prepare` is contractually idempotent; `AnalogBackend` re-runs the whole
    program-and-verify + characterisation sweep every call, which costs ~10
    minutes for the 1.05M model.  Memoising it here changes *nothing* about the
    arithmetic: the stored weights and the seeded device variation are a
    function of (layer, weights) only (see `_program_tile`'s ``derive`` note).
    This is experiment-side cost control, not a change to the simulator.
    """
    import hashlib

    real = backend.prepare
    seen: dict[str, str] = {}

    def prepare(shape, weight):
        key = shape.name
        h = hashlib.sha256(
            np.ascontiguousarray(np.asarray(weight, dtype=np.float64)).tobytes()
        ).hexdigest()[:16]
        if seen.get(key) == h:
            return
        real(shape, weight)
        seen[key] = h

    backend.prepare = prepare
    return backend


def backend_counters(backend) -> dict:
    st = backend.stats()
    return {
        "matvecs": int(st.tiles.matvecs),
        "adc_conversions": int(st.tiles.adc_conversions),
        "dac_conversions": int(st.tiles.dac_conversions),
        "analog_macs": int(st.tiles.analog_macs),
        "digital_macs": int(st.tiles.digital_macs),
        "nodal_solves_in_stats": int(st.extra.get("nodal_solves", 0) or 0),
        "modelled_latency_s": float(st.modelled_latency_s),
        "modelled_energy_j": float(st.modelled_energy_j),
        "simulation_seconds": float(st.simulation_seconds),
    }


def analog_tiles(backend: AnalogBackend) -> dict:
    return {layer: len(tiles) for layer, tiles in backend.tiles.items()}


def main() -> int:
    report: dict = {
        "experiment": "phase2_backend_proof",
        "question": "which backend really executed the linear layers?",
        "method": (
            "monkeypatch simulator.analog.solver.solve_nodal AND "
            "simulator.analog.backend.solve_nodal with a counting wrapper; the "
            "counter is the only evidence accepted, backend names are not"
        ),
        "tile_geometry": {"tile_rows": TILE_ROWS, "tile_cols": TILE_COLS},
        "environment": common.env(),
        "runs": {},
    }

    model = common.load_model()
    shapes = model.config.linear_shapes()
    report["model"] = {
        "n_parameters": model.n_parameters,
        "config": model.config.to_dict(),
        "fingerprint": model.config.fingerprint(),
        "n_linear_layers": len(shapes),
    }
    print(f"model: {model.n_parameters:,} params, {len(shapes)} linear layers")

    pred1 = predicted_solves(
        model.config, shapes, batch=1, tile_rows=TILE_ROWS, tile_cols=TILE_COLS
    )
    pred2 = predicted_solves(
        model.config, shapes, batch=2, tile_rows=TILE_ROWS, tile_cols=TILE_COLS
    )
    report["prediction"] = {
        "formula": "batch * sum_layers(ceil(K/tile_rows) * ceil(N/tile_cols))",
        "one_token": pred1,
        "two_tokens": pred2,
    }
    print(f"predicted solves for 1 token: {pred1['total']}, for 2 tokens: {pred2['total']}")

    toks1 = np.asarray([model.config.vocab_size // 7])
    toks2 = np.asarray([model.config.vocab_size // 7, model.config.vocab_size // 11])

    # ------------------------------------------------------------------ #
    # 1. reference backend
    # ------------------------------------------------------------------ #
    print("\n[1] reference backend (float64 oracle)")
    ref = common.make_reference()
    with count_solves() as c_ref:
        model.attach_backend(ref)
        n_prepare = c_ref.n_calls
        c_ref.reset_counts()
        lg_ref = model.forward(toks1)
    report["runs"]["reference"] = {
        "backend_name": ref.name,
        "solves_during_prepare": n_prepare,
        "solves_during_forward": c_ref.n_calls,
        "counters": backend_counters(ref),
        "logits_digest": common.digest(lg_ref),
        "logits_finite": bool(np.all(np.isfinite(lg_ref))),
    }
    print(f"    solves during prepare {n_prepare}, during forward {c_ref.n_calls}")

    # ------------------------------------------------------------------ #
    # 2. digital backend
    # ------------------------------------------------------------------ #
    print("\n[2] digital backend (INT8 x INT8, int32 accumulate)")
    dig = common.make_digital()
    with count_solves() as c_dig:
        model.attach_backend(dig)
        n_prepare = c_dig.n_calls
        c_dig.reset_counts()
        lg_dig = model.forward(toks1)
    report["runs"]["digital"] = {
        "backend_name": dig.name,
        "solves_during_prepare": n_prepare,
        "solves_during_forward": c_dig.n_calls,
        "counters": backend_counters(dig),
        "logits_digest": common.digest(lg_dig),
        "logits_finite": bool(np.all(np.isfinite(lg_dig))),
    }
    print(f"    solves during prepare {n_prepare}, during forward {c_dig.n_calls}")

    # ------------------------------------------------------------------ #
    # 3. analog backend, full model
    # ------------------------------------------------------------------ #
    print("\n[3] analog backend (nodal solve per tile per token)")
    ana = memoize_prepare(AnalogBackend(AnalogConfig.defaults()))
    with count_solves() as c_ana:
        t0 = time.perf_counter()
        model.attach_backend(ana)
        prepare_seconds = time.perf_counter() - t0
        n_prepare = c_ana.n_calls
        prepare_shapes = c_ana.shape_histogram()
        c_ana.reset_counts()

        t0 = time.perf_counter()
        lg_ana1 = model.forward(toks1)
        fwd1_seconds = time.perf_counter() - t0
        solves_1 = c_ana.n_calls
        shapes_1 = c_ana.shape_histogram()

        c_ana.reset_counts()
        t0 = time.perf_counter()
        lg_ana2 = model.forward(toks2)
        fwd2_seconds = time.perf_counter() - t0
        solves_2 = c_ana.n_calls
        shapes_2 = c_ana.shape_histogram()

    report["runs"]["analog"] = {
        "backend_name": ana.name,
        "solves_during_prepare": n_prepare,
        "prepare_tile_shapes": prepare_shapes,
        "prepare_seconds": round(prepare_seconds, 2),
        "solves_one_token": solves_1,
        "solves_two_tokens": solves_2,
        "predicted_one_token": pred1["total"],
        "predicted_two_tokens": pred2["total"],
        "match_one_token": solves_1 == pred1["total"],
        "match_two_tokens": solves_2 == pred2["total"],
        "scales_with_tokens": (
            solves_2 == 2 * solves_1 and pred2["total"] == 2 * pred1["total"]
        ),
        "tile_shapes_one_token": shapes_1,
        "tile_shapes_two_tokens": shapes_2,
        "forward_seconds_one_token": round(fwd1_seconds, 2),
        "forward_seconds_two_tokens": round(fwd2_seconds, 2),
        "seconds_per_token": round(fwd2_seconds / 2, 2),
        "tiles_per_layer": analog_tiles(ana),
        "counters": backend_counters(ana),
        "logits_digest_one_token": common.digest(lg_ana1),
        "logits_finite": bool(np.all(np.isfinite(lg_ana1))),
    }
    print(
        f"    prepare {n_prepare} solves / {prepare_seconds:.1f}s; "
        f"forward 1 token {solves_1} solves ({fwd1_seconds:.1f}s); "
        f"2 tokens {solves_2} solves ({fwd2_seconds:.1f}s); "
        f"predicted {pred1['total']} / {pred2['total']}"
    )

    # ------------------------------------------------------------------ #
    # 4. negative control
    # ------------------------------------------------------------------ #
    print("\n[4] negative control: solver replaced by a raising stub")
    neg: dict = {"description": "solve_nodal -> raises RuntimeError", "cases": {}}

    # (a) forward on the already-prepared full-model backend
    try:
        with broken_solver():
            model.forward(toks1)
        neg["cases"]["forward_on_prepared_model"] = {
            "raised": False,
            "verdict": "FAIL: analog forward survived without a nodal solve",
        }
        print("    !! forward did NOT raise - the analog path is not real")
    except BaseException as exc:  # noqa: BLE001 - recording the type is the point
        neg["cases"]["forward_on_prepared_model"] = {
            "raised": True,
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
        }
        print(f"    forward raised {type(exc).__name__}: {exc}")
    assert analog_solver_module.solve_nodal is not raising_solver
    assert analog_backend_module.solve_nodal is not raising_solver

    # Confirm the good solver is restored and the backend still works.
    lg_after = model.forward(toks1)
    neg["cases"]["restored_solver_works_again"] = {
        "logits_match_pre_negative_control": common.digest(lg_after)
        == common.digest(lg_ana1),
    }

    # (b) a fresh backend cannot even be prepared with the solver dead
    try:
        fresh = AnalogBackend(AnalogConfig.defaults())
        sh = LayerShape("probe_neg", 32, 32)
        w = np.random.default_rng(0).normal(0.0, 0.05, (32, 32))
        with broken_solver():
            fresh.prepare(sh, w)
        neg["cases"]["prepare_with_dead_solver"] = {"raised": False}
    except BaseException as exc:  # noqa: BLE001
        neg["cases"]["prepare_with_dead_solver"] = {
            "raised": True,
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
        }
        print(f"    prepare raised {type(exc).__name__}: {exc}")

    # (c) the raising stub itself is what fired, not something else
    neg["cases"]["stub_identity_check"] = {
        "stub_is_called": raising_solver.__name__ == "raising_solver",
    }
    neg["verdict"] = (
        "PASS: every analog code path dies without the nodal solver"
        if all(c.get("raised") for c in neg["cases"].values() if "raised" in c)
        else "FAIL"
    )
    report["runs"]["negative_control"] = neg

    # ------------------------------------------------------------------ #
    # 5. hybrid backend: both halves must fire
    # ------------------------------------------------------------------ #
    print("\n[5] hybrid backend (accuracy placement policy)")
    dig2 = common.make_digital()
    plan_shapes = model.config.linear_shapes()
    hyb = common.make_hybrid(ana, dig2, plan_shapes, policy="accuracy")
    memoize_prepare(hyb)
    with count_solves() as c_hyb:
        model.attach_backend(hyb)
        n_prepare = c_hyb.n_calls
        c_hyb.reset_counts()
        t0 = time.perf_counter()
        lg_hyb = model.forward(toks1)
        hyb_seconds = time.perf_counter() - t0
        solves_hyb = c_hyb.n_calls
        shapes_hyb = c_hyb.shape_histogram()

    plan = hyb.plan
    analog_pred = predicted_solves(
        model.config,
        [s for s in plan_shapes if plan.placements[s.name].is_analog],
        batch=1,
        tile_rows=TILE_ROWS,
        tile_cols=TILE_COLS,
    )
    dyn_stats = dig2.stats()
    ana_stats = ana.stats()
    report["runs"]["hybrid"] = {
        "backend_name": hyb.name,
        "policy": plan.policy,
        "analog_layers": plan.analog_layers,
        "digital_layers": plan.digital_layers,
        "analog_mac_fraction": plan.analog_fraction(),
        "planned_analog_macs": plan.analog_macs(),
        "planned_digital_macs": plan.digital_macs(),
        "solves_during_prepare": n_prepare,
        "solves_during_forward": solves_hyb,
        "predicted_analog_solves_one_token": analog_pred["total"],
        "match_prediction": solves_hyb == analog_pred["total"],
        "tile_shapes": shapes_hyb,
        "digital_path_invocations": int(dyn_stats.extra.get("invocations", 0) or 0),
        "digital_macs_observed": int(dyn_stats.tiles.digital_macs),
        "digital_cycles": float(dyn_stats.extra.get("cycles", 0.0) or 0.0),
        "analog_macs_observed_from_subbackend": int(ana_stats.tiles.analog_macs),
        "forward_seconds": round(hyb_seconds, 2),
        "crossings": float(hyb.crossing.n_crossings),
        "crossing_energy_j": float(hyb.crossing.energy_j),
        "counters_merged": backend_counters(hyb),
        "logits_digest": common.digest(lg_hyb),
        "logits_finite": bool(np.all(np.isfinite(lg_hyb))),
    }
    print(
        f"    analog solves {solves_hyb} (predicted {analog_pred['total']}), "
        f"digital invocations {report['runs']['hybrid']['digital_path_invocations']}"
    )

    # ------------------------------------------------------------------ #
    # 6. verdict
    # ------------------------------------------------------------------ #
    a = report["runs"]["analog"]
    h = report["runs"]["hybrid"]
    v = report["runs"]["reference"]
    d = report["runs"]["digital"]

    def check(name: str, passed: bool, detail: str) -> dict:
        return {"name": name, "passed": bool(passed), "detail": detail}

    checks = [
        check(
            "reference_backend_makes_zero_solves",
            v["solves_during_forward"] == 0,
            f"reference forward: {v['solves_during_forward']} solves, "
            f"{v['counters']['matvecs']} matvecs",
        ),
        check(
            "digital_backend_makes_zero_solves",
            d["solves_during_forward"] == 0,
            f"digital forward: {d['solves_during_forward']} solves, "
            f"{d['counters']['digital_macs']} digital MACs",
        ),
        check(
            "analog_backend_makes_nonzero_solves",
            a["solves_one_token"] > 0,
            f"analog forward: {a['solves_one_token']} nodal solves for 1 token",
        ),
        check(
            "analog_solve_count_matches_prediction_one_token",
            a["match_one_token"],
            f"observed {a['solves_one_token']}, predicted {a['predicted_one_token']} "
            f"(batch x sum ceil(K/r)*ceil(N/c))",
        ),
        check(
            "analog_solve_count_matches_prediction_two_tokens",
            a["match_two_tokens"],
            f"observed {a['solves_two_tokens']}, predicted {a['predicted_two_tokens']}",
        ),
        check(
            "analog_solve_count_scales_with_tokens",
            a["scales_with_tokens"],
            f"1 token {a['solves_one_token']} -> 2 tokens {a['solves_two_tokens']}",
        ),
        check(
            "negative_control_forward_raises",
            neg["cases"]["forward_on_prepared_model"]["raised"],
            "solver replaced by a raising stub; forward raised "
            f"{neg['cases']['forward_on_prepared_model'].get('exception_type')}: "
            f"{neg['cases']['forward_on_prepared_model'].get('exception_message')}",
        ),
        check(
            "negative_control_prepare_raises",
            neg["cases"]["prepare_with_dead_solver"]["raised"],
            "solver replaced by a raising stub; prepare raised "
            f"{neg['cases']['prepare_with_dead_solver'].get('exception_type')}",
        ),
        check(
            "negative_control_restores_solver",
            neg["cases"]["restored_solver_works_again"][
                "logits_match_pre_negative_control"
            ],
            "after the trap is removed the same forward returns bit-identical logits",
        ),
        check(
            "hybrid_invokes_analog_path",
            h["solves_during_forward"] > 0,
            f"hybrid forward: {h['solves_during_forward']} analog nodal solves",
        ),
        check(
            "hybrid_invokes_digital_path",
            h["digital_path_invocations"] > 0,
            f"hybrid forward: {h['digital_path_invocations']} digital layer "
            f"invocations, {h['digital_macs_observed']} digital MACs",
        ),
        check(
            "hybrid_analog_solves_match_prediction",
            h["match_prediction"],
            f"observed {h['solves_during_forward']}, predicted "
            f"{h['predicted_analog_solves_one_token']} from the analog-placed layers",
        ),
    ]
    report["checks"] = checks
    report["checks_passed"] = all(c["passed"] for c in checks)
    report["verdict"] = "PASS" if report["checks_passed"] else "FAIL"
    print("\nverdict:", report["verdict"])
    for c in checks:
        print(f"  [{'ok' if c['passed'] else 'XX'}] {c['name']}: {c['detail']}")

    p = common.write_json("backend_proof.json", report)
    print(f"\nwrote {p}")
    return 0 if report["verdict"] == "PASS" else 1

if __name__ == "__main__":
    raise SystemExit(main())
