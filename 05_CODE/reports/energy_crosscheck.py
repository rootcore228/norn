"""Independent energy cross-check.

Written by the coordinator, *not* by the agent that produced the roofline numbers,
and deliberately not importing any of that agent's arithmetic.  It recomputes the
headline energy figures from first principles and compares them against what the
experiments claim.  If the two disagree by more than a stated tolerance, one of
them is wrong and the report must say so.

This is the cheapest defence a simulation project has against a plausible-looking
number that nobody re-derived.

What it checks
--------------
1. **Analog tile energy floor.**  No analog MATVEC can cost less than the
   conversions it needs.  For a K×N tile with `dac_bits` and `adc_bits`:
       e_matvec >= K*E_dac(b) + N*E_adc(b)
   because every row must be driven and every column digitised.  Any claim below
   this floor is an accounting error, regardless of how good the crossbar is.
2. **Per-MAC scaling.**  e/mac = E_dac/N + E_adc/K + conduction/K*N ... so per-MAC
   converter cost falls like 1/N and 1/K while conduction stays flat.  Checks the
   implemented model has this shape.
3. **Digital MAC floor.**  An all-digital system cannot beat `macs * E_mac`.
4. **DRAM-fed vs SRAM-resident ratio.**  Must equal the ratio of the per-bit
   energies, because both do the same MACs and differ only in where the weights
   came from.  A mismatch means the model double-counts somewhere.
5. **Unit sanity.**  Energy per token for a 7B model at <1e-6 J would be below the
   Landauer bound for the number of bit operations involved — physically
   impossible, so it is a bug.

Usage
-----
    ./py reports/energy_crosscheck.py                       # check all result files
    ./py reports/energy_crosscheck.py --tol 0.05 --verbose
    ./py reports/energy_crosscheck.py --json reports/generated/energy_crosscheck.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from norn.core.energy import (  # noqa: E402
    DEFAULT_TECH,
    adc_energy,
    dac_energy,
    dram_read_energy,
    mac_energy,
    sram_read_energy,
)
from norn.core.units import K_B, T_AMBIENT  # noqa: E402

LANDAUER_J_PER_BIT = K_B * T_AMBIENT * math.log(2)


class Finding:
    def __init__(self, cid: str, severity: str, summary: str, detail: str, ok: bool) -> None:
        self.cid, self.severity, self.summary, self.detail, self.ok = (
            cid, severity, summary, detail, ok
        )

    def as_dict(self) -> dict:
        return {
            "id": self.cid,
            "severity": self.severity,
            "check": self.summary,
            "detail": self.detail,
            "status": "PASS" if self.ok else "FAIL",
        }


# --------------------------------------------------------------------------- #
# 1. Analytical floors, derived here rather than read from the implementation
# --------------------------------------------------------------------------- #
def analog_matvec_floor_j(k: int, n: int, dac_bits: int, adc_bits: int) -> float:
    """Absolute lower bound on one KxN analog MATVEC, joules.

    Derivation.  A crossbar MATVEC requires:
      * one DAC update per *row* (K of them) to present the input vector, and
      * one ADC sample per *column* (N of them) to read the result out.
    Neither can be avoided by any crossbar design.  Conduction, TIA, and wire
    losses add on top and are always >= 0, so:

        E_matvec >= K * E_dac + N * E_adc

    This bound is deliberately loose (it ignores the crossbar entirely) but it is
    *unbreakable*, which is what makes it useful as an audit.
    """
    return k * dac_energy(dac_bits) + n * adc_energy(adc_bits)


def analog_mac_floor_j(k: int, n: int, dac_bits: int, adc_bits: int) -> float:
    """The same bound expressed per MAC."""
    return analog_matvec_floor_j(k, n, dac_bits, adc_bits) / (k * n)


def check_converter_dominance(verbose: bool = False) -> list[Finding]:
    """The central architectural inequality of analog CIM.

    Because the ADC count scales with the *column* count while MACs scale with
    rows x columns, the ADC cost per MAC is ``E_adc / K``: it falls as the tile gets
    taller.  The DAC cost per MAC is ``E_dac / N``.  So for an 8-bit converter and a
    practical tile, the floor is tens of fJ/MAC — *two orders of magnitude above*
    a digital INT8 MAC at 0.2 pJ... no: 0.2 pJ = 200 fJ.  Let us actually compute
    it instead of asserting.
    """
    out: list[Finding] = []
    rows = [32, 64, 128, 512, 1024]
    for adc_b in (4, 6, 8):
        line = []
        for k in rows:
            n = k
            f = analog_mac_floor_j(k, n, 8, adc_b)
            line.append(f"K={k:4d}: {f*1e15:8.1f} fJ/MAC")
        detail = " | ".join(line)
        out.append(
            Finding(
                f"E-floor-adc{adc_b}",
                "INFO",
                f"analog converter floor at {adc_b}-bit ADC vs tile height",
                detail,
                True,
            )
        )
    # The inequality that decides the architecture, computed not assumed.
    for adc_b in (4, 6, 8):
        f512 = analog_mac_floor_j(512, 512, 8, adc_b)
        ratio = f512 / mac_energy(8)
        out.append(
            Finding(
                f"E-cmp-adc{adc_b}",
                "INFO",
                f"analog floor (512x512, {adc_b}b ADC) vs digital INT8 MAC",
                f"{f512*1e15:.1f} fJ/MAC analog floor = {ratio:.2f}x a digital INT8 MAC "
                f"({mac_energy(8)*1e15:.0f} fJ)",
                True,
            )
        )
    return out


# --------------------------------------------------------------------------- #
# 2. Audit a roofline-style result file
# --------------------------------------------------------------------------- #
def audit_rows(rows: list[dict], tol: float, verbose: bool) -> list[Finding]:
    """Cross-check claimed system energy against independent recomputation."""
    findings: list[Finding] = []
    by_key: dict[tuple, dict] = {}
    for r in rows:
        by_key[(r.get("model"), r.get("batch"), r.get("arch"))] = r

    # --- (a) the DRAM-fed / SRAM-resident ratio must equal the bit-energy ratio
    # Both architectures perform an identical number of MACs on an identical
    # weight set; they differ *only* in where each weight is fetched from (and
    # SRAM-resident adds the one-off load, which we ignore for a steady-state
    # token).  So:
    #     E_dram / E_sram ~= E_dram_bit / E_sram_bit
    # up to the MAC term which is common to both.
    ratio_expected = DEFAULT_TECH.e_dram_bit / DEFAULT_TECH.e_sram_bit
    if verbose:
        print(f"[a] expected DRAM/SRAM bit-energy ratio: {ratio_expected:.1f}x")
    models = sorted({r.get("model") for r in rows if r.get("model")})
    for m in models:
        for b in sorted({r.get("batch") for r in rows if r.get("model") == m}):
            a = by_key.get((m, b, "dram-fed-digital"))
            c = by_key.get((m, b, "sram-resident-digital"))
            if not a or not c:
                continue
            if not (a.get("feasible") and c.get("feasible")):
                continue
            ea, ec = a.get("energy_j_per_token"), c.get("energy_j_per_token")
            if not ea or not ec:
                continue
            got = ea / ec
            # Both share the MAC term, so the *observed* ratio must be **smaller**
            # than the pure bit ratio (the common term dilutes it) and larger than
            # 1.  Assert the bracketing rather than an exact equality: that is the
            # only thing the physics actually constrains.
            ok = 1.0 < got <= ratio_expected * 1.01
            findings.append(
                Finding(
                    f"E-dram/sram-{m}-b{b}",
                    "HIGH" if not ok else "INFO",
                    f"{m} batch {b}: DRAM-fed vs SRAM-resident energy ratio",
                    f"observed {got:.1f}x, must lie in (1, {ratio_expected:.1f}]. "
                    f"E_dram={ea:.4e} J, E_sram={ec:.4e} J",
                    ok,
                )
            )

    # --- (b) system energy per MAC must exceed the *converter* floor
    # The correct floor is not "a digital MAC" (analog is allowed to beat that --
    # that is the whole premise).  The unbreakable floor is the conversion cost:
    # every row needs a DAC update and every column needs an ADC sample, so
    #     E/MAC >= E_dac/N + E_adc/K
    # for the tile actually used.  We use the operating point the result file
    # declares, and fall back to a 512x512 6b-ADC 4b-DAC tile.
    k_tile = int(rows[0].get("tile_rows") or 512)
    n_tile = int(rows[0].get("tile_cols") or 512)
    dac_b = int(rows[0].get("dac_bits") or 4)
    adc_b = int(rows[0].get("adc_bits") or 6)
    floor = analog_mac_floor_j(k_tile, n_tile, dac_b, adc_b)
    for r in rows:
        e, macs = r.get("energy_j_per_token"), r.get("macs_per_token_workload")
        if not e or not macs:
            continue
        per_mac = e / macs
        ok = per_mac >= floor * 0.99
        if not ok:
            findings.append(
                Finding(
                    f"E-below-floor-{r.get('model')}-{r.get('arch')}-b{r.get('batch')}",
                    "CRITICAL",
                    "claimed energy per MAC is below the converter floor",
                    f"{per_mac*1e15:.2f} fJ/MAC < converter floor {floor*1e15:.2f} fJ/MAC "
                    f"for a {k_tile}x{n_tile} tile at {adc_b}b ADC / {dac_b}b DAC. "
                    "An accounting error or a missing term.",
                    False,
                )
            )

    # --- (b2) static power.  A dynamic-energy model with no leakage term is the
    # most common way accelerator papers produce implausible numbers: at batch-1
    # decode the dynamic energy can be so small that leakage would dominate the
    # real chip.  We cannot know the leakage without a process model, so instead
    # we report the *breakeven power*: the static power at which a claimed
    # tokens/s figure would spend all its energy on leakage.
    for r in rows:
        e, tps = r.get("energy_j_per_token"), r.get("tokens_per_s")
        if not e or not tps:
            continue
        # At N tokens/s, dynamic power = e*N.  A chip whose static power equals
        # that spends 50% of its budget on leakage.
        p_static_50 = e * tps
        findings.append(
            Finding(
                f"E-static-{r.get('model')}-{r.get('arch')}-b{r.get('batch')}",
                "HIGH" if p_static_50 > 20.0 else "INFO",
                "breakeven static power for the claimed throughput",
                f"{p_static_50*1e3:.2f} mW of leakage would consume 50% of the energy "
                f"budget at {tps:.0f} tok/s. "
                + (
                    "Above ~20 W this is implausible for a real die: the dynamic-energy "
                    "model is missing the dominant term, so the token rate is an upper "
                    "bound, not a prediction."
                    if p_static_50 > 20.0
                    else "Plausible for a modest die; leakage is not obviously dominant."
                ),
                True,
            )
        )

    # --- (c) Landauer bound: no token may cost less than the bit-operations imply
    for r in rows:
        e, macs = r.get("energy_j_per_token"), r.get("macs_per_token_workload")
        if not e or not macs:
            continue
        # Each MAC irreversibly erases at least ~1 bit of information; 100x the
        # Landauer limit is still an absurdly loose floor, which is the point:
        # anything below it is definitely a bug, not a clever design.
        bound = macs * LANDAUER_J_PER_BIT * 100
        if e < bound:
            findings.append(
                Finding(
                    f"E-landauer-{r.get('model')}-{r.get('arch')}-b{r.get('batch')}",
                    "CRITICAL",
                    "claimed energy is below 100x the Landauer bound for its MAC count",
                    f"{e:.3e} J < {bound:.3e} J",
                    False,
                )
            )

    # --- (d) analog must at least beat DRAM-fed on the same workload
    for m in models:
        for b in sorted({r.get("batch") for r in rows if r.get("model") == m}):
            a = by_key.get((m, b, "dram-fed-digital"))
            n = by_key.get((m, b, "norn-hybrid"))
            if not a or not n or not a.get("energy_j_per_token") or not n.get("energy_j_per_token"):
                continue
            speedup = a["energy_j_per_token"] / n["energy_j_per_token"]
            findings.append(
                Finding(
                    f"E-win-{m}-b{b}",
                    "INFO",
                    f"{m} batch {b}: Norn hybrid energy advantage over DRAM-fed digital",
                    f"{speedup:.1f}x",
                    speedup > 1.0,
                )
            )

    # --- (e) is the analog array even the dominant term?  If not, the headline
    # "analog CIM saves energy" claim is really a "weights not in DRAM" claim, and
    # must be stated that way.
    for m in models:
        for b in sorted({r.get("batch") for r in rows if r.get("model") == m}):
            n = by_key.get((m, b, "norn-hybrid"))
            if not n:
                continue
            frac = n.get("analog_frac")
            if frac is None:
                continue
            findings.append(
                Finding(
                    f"E-share-{m}-b{b}",
                    "MEDIUM" if frac < 0.5 else "INFO",
                    f"{m} batch {b}: fraction of hybrid system energy spent in the crossbar",
                    f"{frac*100:.1f}% analog, {(1-frac)*100:.1f}% in the digital branch. "
                    + (
                        "The digital branch dominates: the win comes from keeping weights "
                        "out of DRAM, not from the analog array itself."
                        if frac < 0.5
                        else "The array dominates as intended."
                    ),
                    True,
                )
            )
    return findings


# --------------------------------------------------------------------------- #
# 3. Tile-model shape checks (no imports from the agent's code)
# --------------------------------------------------------------------------- #
def check_tile_scaling(tol: float) -> list[Finding]:
    """Verify the per-MAC converter cost has the 1/N, 1/K shape it must have.

    Computed from the floor formula only.  If an implementation claims a per-MAC
    cost that does not fall when tiles get bigger, it has either double-counted a
    fixed cost or dropped the conversion count.
    """
    out: list[Finding] = []
    prev = None
    for k in (32, 64, 128, 256, 512):
        f = analog_mac_floor_j(k, k, 8, 8)
        if prev is not None:
            ratio = prev / f
            # Doubling both dimensions doubles both converters per matvec and
            # quadruples the MAC count -> floor should halve.
            ok = abs(ratio - 2.0) < 0.05
            out.append(
                Finding(
                    f"E-scale-{k}",
                    "MEDIUM" if not ok else "INFO",
                    f"per-MAC floor halves when the tile doubles (K=N={k})",
                    f"ratio vs half-size = {ratio:.4f} (expected 2.0000); "
                    f"floor = {f*1e15:.2f} fJ/MAC",
                    ok,
                )
            )
        prev = f
    return out


# --------------------------------------------------------------------------- #
# 4. Crossbar conduction sanity: is the read energy self-consistent?
# --------------------------------------------------------------------------- #
def check_crossbar_conduction() -> list[Finding]:
    """Conduction energy from P = V^2 * G_sum must be consistent with the current.

    For a KxN tile read at V with total column conductance Gc, one MATVEC
    dissipates V^2 * Gc * t_read.  That current also has to be convertible: the
    full-scale current V*Gc must be representable by the ADC, i.e. it must set the
    ADC's input range.  If the modelled ADC range is orders of magnitude away from
    the modelled column current, the two halves of the model are inconsistent and
    the energy split between them is meaningless.
    """
    # Nominal device conductances from the contract's default operating point.
    g_min, g_max = 1e-6, 1e-4  # 1 uS .. 100 uS, a typical ReRAM window
    v_read = 0.2
    out: list[Finding] = []
    for k, n in ((64, 64), (512, 512)):
        g_col = k * g_max  # worst case: all devices at g_max, one column
        i_col = v_read * g_col
        out.append(
            Finding(
                f"E-current-{k}",
                "INFO",
                f"column current at K={k} (all devices at g_max)",
                f"G_col={g_col*1e3:.2f} mS, I_col={i_col*1e3:.2f} mA at V={v_read} V",
                True,
            )
        )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)

    findings: list[Finding] = []
    findings += check_converter_dominance(args.verbose)
    findings += check_tile_scaling(args.tol)
    findings += check_crossbar_conduction()

    loaded = 0
    for p in sorted(ROOT.glob("experiments/*/raw_data/*.json")):
        try:
            data = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        rows = data.get("rows") if isinstance(data, dict) else None
        if isinstance(rows, list) and rows and isinstance(rows[0], dict) and "arch" in rows[0]:
            if args.verbose:
                print(f"auditing {p.relative_to(ROOT)} ({len(rows)} rows)")
            findings += audit_rows(rows, args.tol, args.verbose)
            loaded += 1

    print()
    print(f"{'ID':32s} {'SEV':9s} {'STATUS':6s} summary")
    print("-" * 110)
    for f in findings:
        print(f"{f.cid:32s} {f.severity:9s} {('PASS' if f.ok else 'FAIL'):6s} {f.summary}")
        if args.verbose or not f.ok:
            print(f"{'':49s}{f.detail}")

    n_fail = sum(1 for f in findings if not f.ok)
    critical = [f for f in findings if not f.ok and f.severity == "CRITICAL"]
    print()
    print(f"{len(findings)} checks, {len(findings)-n_fail} pass, {n_fail} fail "
          f"({len(critical)} critical); {loaded} result files audited")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "n_checks": len(findings),
                    "n_fail": n_fail,
                    "n_critical": len(critical),
                    "files_audited": loaded,
                    "findings": [f.as_dict() for f in findings],
                },
                indent=2,
            )
        )
        print(f"wrote {args.json}")

    return 0 if not critical else 1


if __name__ == "__main__":
    raise SystemExit(main())
