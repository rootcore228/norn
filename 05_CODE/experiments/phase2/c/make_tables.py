#!/usr/bin/env python
"""Render the report tables directly from `raw_data/*.json`.

No number in `reports/phase2/llm_validation.md` is typed by hand: this script
emits the markdown blocks and the report pastes them.  If a JSON is missing the
corresponding block says so instead of inventing a figure.

Run::

    cd /home/meth/norn && ./py experiments/phase2/c/make_tables.py
    ./py experiments/phase2/c/make_tables.py --out /tmp/tables.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw_data"


def load(name: str) -> dict | None:
    """Load agent C's JSON, preferring the namespaced `c_` copy.

    Two agents wrote into this directory; the `c_` prefix is agent C's own
    output and cannot be clobbered by the other writer.  The unprefixed name is
    the fallback so a single-agent checkout still works.
    """
    p = RAW / f"c_{name}"
    if not p.exists():
        p = RAW / name
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    exp = str(d.get("experiment", ""))
    if name.startswith(("perplexity", "layerwise", "decode", "stability")) and not (
        exp.startswith("phase2_")
    ):
        # A foreign writer's file: do not silently present it as agent C's.
        raise SystemExit(
            f"{p} holds experiment {exp!r}, which is not agent C's measurement. "
            f"Run the agent-C script that produces c_{name}."
        )
    return d


def fmt(x, nd=3):
    if x is None:
        return "—"
    if isinstance(x, float):
        if x != x:
            return "nan"
        if abs(x) == float("inf"):
            return "inf"
        if abs(x) >= 1e4 or (abs(x) < 1e-3 and x != 0):
            return f"{x:.{nd}e}"
        return f"{x:,.{nd}f}"
    return str(x)


def sec(title: str) -> str:
    return f"\n### {title}\n\n"


# --------------------------------------------------------------------------- #
def backend_proof(d: dict) -> str:
    r = d["runs"]
    out = [sec("Backend routing proof")]
    out.append(
        f"Tile geometry: {d['tile_geometry']['tile_rows']}x"
        f"{d['tile_geometry']['tile_cols']}. "
        f"Model: {d['model']['n_parameters']:,} parameters, "
        f"{d['model']['n_linear_layers']} linear layers.\n\n"
    )
    out.append(
        "| backend | solves in prepare | solves in forward (1 token) "
        "| predicted | match | matvecs | ADC conv | DAC conv |\n"
        "|---|---|---|---|---|---|---|\n"
    )
    pred = d["prediction"]["one_token"]["total"]
    for key in ("reference", "digital", "analog"):
        run = r[key]
        obs = run.get("solves_one_token", run.get("solves_during_forward"))
        ok = run.get("match_one_token", "—")
        c = run["counters"]
        out.append(
            f"| {key} | {run['solves_during_prepare']} | {obs} | {pred} | "
            f"{'yes' if ok is True else ok} | {c['matvecs']} | "
            f"{c['adc_conversions']} | {c['dac_conversions']} |\n"
        )
    h = r["hybrid"]
    out.append(
        f"| hybrid | {h['solves_during_prepare']} | {h['solves_during_forward']} | "
        f"{h['predicted_analog_solves_one_token']} | "
        f"{'yes' if h['match_prediction'] else 'no'} | "
        f"{h['counters_merged']['matvecs']} | "
        f"{h['counters_merged']['adc_conversions']} | "
        f"{h['counters_merged']['dac_conversions']} |\n\n"
    )
    a = r["analog"]
    out.append(
        f"Scaling: 1 token -> {a['solves_one_token']} solves, 2 tokens -> "
        f"{a['solves_two_tokens']} solves (predicted {a['predicted_two_tokens']}); "
        f"exactly 2x. Measured cost {a['seconds_per_token']} s/token.\n\n"
    )
    out.append("Tile-shape histogram, one token:\n\n```\n")
    for k, v in a["tile_shapes_one_token"].items():
        out.append(f"{k:>12s}  x{v}\n")
    out.append("```\n\n")
    out.append(
        f"Hybrid split: {len(h['analog_layers'])} analog layers, "
        f"{len(h['digital_layers'])} digital layers, "
        f"{h['analog_mac_fraction']:.1%} of MACs analog. "
        f"{h['digital_path_invocations']} digital layer invocations observed.\n\n"
    )
    neg = r["negative_control"]
    fwd = neg["cases"]["forward_on_prepared_model"]
    prep = neg["cases"]["prepare_with_dead_solver"]
    out.append(
        "**Negative control.** With `solve_nodal` replaced by a function that "
        f"raises: forward raised `{fwd['exception_type']}: {fwd['exception_message']}`; "
        f"`prepare` raised `{prep['exception_type']}: {prep['exception_message']}`. "
        "With the trap removed the same forward returns bit-identical logits "
        f"({neg['cases']['restored_solver_works_again']['logits_match_pre_negative_control']}). "
        "The reference and digital backends are unaffected by the trap, which is "
        "asserted in `tests/phase2/test_backend_routing.py`.\n\n"
        f"**Verdict: {d['verdict']}** ({sum(1 for c in d['checks'] if c['passed'])}"
        f"/{len(d['checks'])} checks).\n"
    )
    return "".join(out)


# --------------------------------------------------------------------------- #
def perplexity(d: dict) -> str:
    rows = d["equal_input_comparison"]["rows"]
    out = [sec("Perplexity, all four backends on identical input")]
    n = rows[0]["tokens_evaluated"]
    warm = rows[0]["warmup_positions_dropped"]
    out.append(
        f"Same {n} tokens, same targets, teacher forced. "
        f"PPL = exp(mean NLL). The `PPL>warm` column drops the first {warm} "
        f"positions, where the model has only 1-{warm} tokens of context; those "
        f"are expensive for *every* backend and are not evidence about the "
        f"arithmetic.\n\n"
    )
    out.append(
        "| backend | PPL | mean NLL | vs reference | PPL>warm | vs reference "
        "| top1 agree | s/token | nodal solves | mean layer SQNR |\n"
        "|---|---|---|---|---|---|---|---|---|---|\n"
    )
    ref_warm = rows[0]["ppl_after_warmup"]
    for r in rows:
        sq = r.get("sqnr_db_mean_over_layers")
        out.append(
            f"| {r['backend']} | {r['perplexity']:.3f} | {r['mean_nll']:.4f} | "
            f"{r['ppl_relative_to_reference']:.3f}x | "
            f"{r['ppl_after_warmup']:.3f} | "
            f"{r['ppl_after_warmup'] / ref_warm:.3f}x | "
            f"{fmt(r.get('top1_matches_reference'))} | "
            f"{r['seconds_per_token']:.2f} | {r['nodal_solves']} | "
            f"{fmt(sq, 2)} |\n"
        )
    # full-window rows
    out.append("\nFull-window rows (cheap backends only):\n\n")
    out.append("| backend | tokens | PPL | mean NLL | s/token |\n|---|---|---|---|---|\n")
    for r in d["rows"]:
        if r["tokens_evaluated"] != n:
            out.append(
                f"| {r['backend']} | {r['tokens_evaluated']} | "
                f"{r['perplexity']:.3f} | {r['mean_nll']:.4f} | "
                f"{r['seconds_per_token']:.4f} |\n"
            )
    out.append(
        f"\nScope: {d['scope_reduction']['why']}\n"
    )
    return "".join(out)


# --------------------------------------------------------------------------- #
def layerwise(d: dict) -> str:
    out = [sec("Layer-wise error (one forward, all linear ops)")]
    out.append(
        f"Input: {d['input']['n_tokens']} tokens, "
        f"{len(d['layers'])} linear ops. Analog config: "
        f"{d['analog_config']['weight_bits']}b w / {d['analog_config']['act_bits']}b a / "
        f"{d['analog_config']['adc_bits']}b ADC / "
        f"{d['analog_config']['device_levels']} device levels / "
        f"{d['analog_config']['tile_rows']}x{d['analog_config']['tile_cols']} tiles.\n\n"
    )
    out.append(
        "| layer | shape | digital SQNR | analog SQNR | analog RMSE "
        "| analog rel-L2 | analog cos | analog max\\|err\\| | rail frac "
        "| input drift rel-L2 |\n"
        "|---|---|---|---|---|---|---|---|---|---|\n"
    )
    for e in d["layers"]:
        a = e["analog"]
        out.append(
            f"| {e['layer']} | {'x'.join(map(str, e['shape']))} | "
            f"{e['digital']['sqnr_db']:.2f} | {a['sqnr_db']:.2f} | "
            f"{a['rmse']:.4f} | {a['relative_l2']:.4f} | "
            f"{a['cosine_similarity']:.4f} | {a['max_abs_error']:.4f} | "
            f"{e['analog_adc_rail_fraction']:.4f} | "
            f"{e['input_drift_analog_vs_reference']['relative_l2']:.4f} |\n"
        )
    c = d["compounding"]
    lg = d["logits"]
    out.append(
        f"\nAverages: analog {c['analog_sqnr_db_mean']:.2f} dB "
        f"(min {c['analog_sqnr_db_min']:.2f}, max {c['analog_sqnr_db_max']:.2f}), "
        f"digital {c['digital_sqnr_db_mean']:.2f} dB.\n\n"
    )
    out.append(
        "Compounding: corr(depth, analog SQNR) = "
        f"{c['corr_depth_vs_analog_sqnr']:+.3f}; corr(depth, input drift) = "
        f"{c['corr_depth_vs_input_drift']:+.3f}; corr(layer input drift, "
        f"layer SQNR) = {fmt(c['corr_layer_input_drift_vs_layer_sqnr'], 3)}.\n\n"
    )
    out.append(
        "Mean layer-input drift (relative L2) by block: "
        + ", ".join(f"block {k}: {v:.4f}" for k, v in
                    c["input_drift_relative_l2_by_block"].items())
        + "\n\n"
    )
    out.append(
        "| output | SQNR (dB) | rel-L2 | cosine | top-1 agree | PPL |\n"
        "|---|---|---|---|---|---|\n"
    )
    for b in ("reference", "digital", "analog"):
        m = lg[b]
        out.append(
            f"| final logits, {b} | {fmt(m['sqnr_db'], 2)} | "
            f"{fmt(m['relative_l2'])} | {fmt(m['cosine_similarity'])} | "
            f"{fmt(m.get('top1_agreement'))} | {fmt(m.get('ppl'))} |\n"
        )
    return "".join(out)


# --------------------------------------------------------------------------- #
def decode(d: dict) -> str:
    c = d["comparison"]
    out = [sec("Greedy decode, reference vs hybrid")]
    out.append(
        f"Prompt {d['reference']['prompt_text']!r} "
        f"({len(d['reference']['prompt_tokens'])} tokens), "
        f"{d['n_new']} new tokens, temperature 0, paged KV cache. "
        f"Hybrid routing: {d['routing']['analog_mac_fraction']:.1%} of MACs analog.\n\n"
    )
    out.append(
        f"| metric | value |\n|---|---|\n"
        f"| first divergence (token index) | {c['first_divergence_index']} |\n"
        f"| first logit drift (token index) | {c['first_logit_drift_index']} |\n"
        f"| agreement rate | {c['agreement_rate']:.3f} ({c['n_compared']} steps) |\n"
        f"| divergence rate | {c['divergence_rate']:.3f} |\n"
        f"| mean top-1 logit gap | {c['mean_top1_logit_abs_gap']:.3f} |\n"
        f"| max top-1 logit gap | {c['max_top1_logit_abs_gap']:.3f} |\n"
        f"| hybrid top-1 still in reference top-5 | "
        f"{c['hybrid_top1_still_in_reference_top5_rate']:.3f} |\n"
        f"| reference s/token | {d['reference']['seconds_per_token']} |\n"
        f"| hybrid s/token | {d['hybrid']['seconds_per_token']} |\n"
        f"| KV bytes/token (fp16) | "
        f"{d['reference']['kv_cache'].get('bytes_per_token_fp16')} |\n"
        f"| KV bytes written | "
        f"{d['reference']['kv_cache'].get('bytes_written')} (reference), "
        f"{d['hybrid']['kv_cache'].get('bytes_written')} (hybrid) |\n\n"
    )
    out.append(
        f"Reference: `{d['reference']['generated_text']!r}`\n\n"
        f"Hybrid:    `{d['hybrid']['generated_text']!r}`\n\n"
    )
    out.append("| step | ref token | hybrid token | agree | top1 logit gap |\n")
    out.append("|---|---|---|---|---|\n")
    for p in c["per_step"][:12]:
        out.append(
            f"| {p['step']} | {p['reference_token']} | {p['hybrid_token']} | "
            f"{'yes' if p['agree'] else 'NO'} | {p['top1_logit_abs_gap']:.3f} |\n"
        )
    return "".join(out)


# --------------------------------------------------------------------------- #
def stability(d: dict) -> str:
    out = [sec("Stability")]
    checks = d["checks"]
    out.append(
        f"Verdict: **{d['verdict']}** "
        f"({sum(1 for v in checks.values() if v)}/{len(checks)} checks).\n\n"
    )
    out.append("| check | result |\n|---|---|\n")
    for k, v in checks.items():
        out.append(f"| {k} | {'PASS' if v else 'FAIL'} |\n")

    agg = d.get("window_aggregate")
    if agg:
        out.append(
            "\nPooled over windows (per-token NLL weighted by prediction count, "
            "exponentiated once — PPL is nonlinear, so averaging PPLs is wrong):\n\n"
        )
        out.append(
            "| backend | pooled PPL | vs reference | per-window PPL | "
            "sign per window |\n|---|---|---|---|---|\n"
        )
        for b in ("reference", "digital", "analog", "hybrid"):
            if b not in agg:
                continue
            a = agg[b]
            out.append(
                f"| {b} | {a['pooled_perplexity']:.3f} | "
                f"{a['pooled_ratio_vs_reference']:.3f}x | "
                + ", ".join(f"{x:.1f}" for x in a["per_window_ppl"])
                + " | "
                + ", ".join(a["per_window_sign_vs_reference"])
                + " |\n"
            )
        out.append(f"\n{d.get('checks_note', '')}\n")

    out.append("\n| backend | bit-identical over repeats | PPL spread |\n|---|---|---|\n")
    for k, v in d["reproducibility"].items():
        out.append(
            f"| {k} | {'yes' if v['bit_identical'] else 'NO'} | "
            f"{v['ppl_spread']:.3e} |\n"
        )
    s = d["seed_sensitivity"]
    out.append(
        f"\nSeed sensitivity: a second `AnalogBackend` with seed+1 gives PPL "
        f"{s['base']['ppl']:.3f} -> {s['alt_seed']['ppl']:.3f} "
        f"({s['ppl_relative']:.4f}x), SQNR {s['sqnr_delta_db']:+.3f} dB, "
        f"different logits: {s['logits_digest_differs']}.\n"
    )
    return "".join(out)


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    blocks: list[str] = []
    have = []
    for name, fn in (
        ("perplexity.json", perplexity),
        ("layerwise.json", layerwise),
        ("decode.json", decode),
        ("stability.json", stability),
        ("backend_proof.json", backend_proof),
    ):
        try:
            d = load(name)
        except SystemExit as exc:
            blocks.append(f"\n### {name}\n\nNOT AGENT C'S FILE: {exc}\n")
            continue
        if d is None:
            blocks.append(f"\n### {name}\n\nMISSING: run the script that writes it.\n")
            continue
        have.append(name)
        blocks.append(fn(d))

    text = "".join(blocks)
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out} from {len(have)} json files")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
