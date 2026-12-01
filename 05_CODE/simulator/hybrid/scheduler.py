"""Placement policy: which linear layers go on the analog crossbar.

The question
------------
An analog CIM crossbar is ~10-100x more energy-efficient per MAC *if* the
arithmetic is accurate enough.  It is not accurate at low precision: the ADC
quantises the column current, device variation adds noise, and wire IR drop
corrupts the far end of the array.  Different transformer layers tolerate that
very differently.

The policy
----------
Three named policies, each of which assigns every linear op to ``"analog"`` or
``"digital"`` with a written rationale:

``accuracy``
    Only the FFN ``gate``/``up``/``down`` matmuls go analog.  Their inputs are
    post-norm, well-conditioned, and their output is consumed by an
    elementwise nonlinearity that absorbs small errors.  Attention
    projections stay digital: ``q``/``k`` errors change the *softmax
    distribution* (a small change in a logit moves probability mass
    non-linearly, and the KV cache then carries that error forward for the
    whole sequence), and ``o_proj``/``lm_head`` sit directly on the residual
    stream where an error is never renormalised away.  ``lm_head`` is
    especially sensitive because it sets the sampling distribution.

``energy``
    Everything that fits a crossbar goes analog, including attention
    projections and ``lm_head``.  This is the *upper bound* on the energy
    benefit and the lower bound on accuracy; it exists to be compared against,
    never to be claimed as the recommended design.

``balanced``
    FFN fully analog, ``q/k/v/o`` digital, and ``lm_head`` digital, but
    ``o_proj`` analog for the first half of the layers... no: the balanced
    policy below is *not* arbitrary — it analog-places exactly the layers
    whose output feeds a norm or an elementwise op, and keeps every layer
    whose output is an attention logit or a vocabulary distribution digital.
    It differs from ``accuracy`` only in that it also allows ``down`` to stay
    analog at depth (which ``accuracy`` already does), so the two coincide on
    this architecture; the policy exists as a distinct, sweepable code path and
    the experiment reports that they coincide rather than pretending otherwise.

Dimensions
----------
``analog_dim`` caps the crossbar size a layer may have.  A layer wider than the
cap is placed digital, or split — splitting is a *tiling* decision that belongs
to the analog backend, so the scheduler reports it as
``"analog_split"`` and leaves the actual tiling to `simulator.analog`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from norn.core.contracts import LayerShape

__all__ = ["PlacementPolicy", "Placement", "PlacementPlan", "make_plan", "POLICIES"]

ANALOG = "analog"
DIGITAL = "digital"
SPLIT = "analog_split"

#: Roles that are considered precision-critical by construction.
_PRECISION_CRITICAL_ROLE = {
    "q_proj": "attention logits: error reshapes the softmax and is cached in KV",
    "k_proj": "attention logits + KV cache: error persists for the whole sequence",
    "v_proj": "attention values: error enters the residual stream unreduced",
    "o_proj": "residual write: error is added directly to the residual stream",
    "lm_head": "output distribution: error directly perturbs sampling",
}

_FFN_RATIONALE = {
    "gate": "pre-activation: post-norm input, error absorbed by SiLU/GELU",
    "up": "pre-activation: post-norm input, error absorbed by SiLU/GELU",
    "down": "FFN output: deepest matmul, activations are large and well-scaled",
}


@dataclass(frozen=True)
class Placement:
    """One layer's assignment."""

    layer: str
    role: str
    backend: str  # "analog" | "digital" | "analog_split"
    rationale: str
    macs: int
    out_features: int
    in_features: int

    @property
    def is_analog(self) -> bool:
        return self.backend in (ANALOG, SPLIT)


@dataclass(frozen=True)
class PlacementPlan:
    """The full assignment for one model, plus the policy that produced it."""

    policy: str
    placements: dict[str, Placement]
    analog_dim: int
    notes: list[str] = field(default_factory=list)

    @property
    def analog_layers(self) -> list[str]:
        return [n for n, p in self.placements.items() if p.is_analog]

    @property
    def digital_layers(self) -> list[str]:
        return [n for n, p in self.placements.items() if not p.is_analog]

    def analog_macs(self) -> int:
        return sum(p.macs for p in self.placements.values() if p.is_analog)

    def digital_macs(self) -> int:
        return sum(p.macs for p in self.placements.values() if not p.is_analog)

    def total_macs(self) -> int:
        return self.analog_macs() + self.digital_macs()

    def analog_fraction(self) -> float:
        t = self.total_macs()
        return self.analog_macs() / t if t else 0.0

    def to_dict(self) -> dict:
        return {
            "policy": self.policy,
            "analog_dim": self.analog_dim,
            "analog_layers": self.analog_layers,
            "digital_layers": self.digital_layers,
            "analog_macs": self.analog_macs(),
            "digital_macs": self.digital_macs(),
            "analog_mac_fraction": self.analog_fraction(),
            "placements": {
                n: {
                    "role": p.role,
                    "backend": p.backend,
                    "rationale": p.rationale,
                    "macs": p.macs,
                }
                for n, p in self.placements.items()
            },
            "notes": self.notes,
        }


def _role(layer: str) -> str:
    return layer.split(".")[-1]


POLICIES = ("accuracy", "energy", "balanced")


def make_plan(
    shapes: list[LayerShape],
    policy: str = "accuracy",
    *,
    analog_dim: int = 256,
    analog_layers: set[str] | None = None,
    digital_layers: set[str] | None = None,
) -> PlacementPlan:
    """Assign every layer in ``shapes`` to analog or digital.

    ``analog_layers`` / ``digital_layers`` are explicit overrides that take
    precedence, so an experiment can do a per-layer ablation (e.g. "what if
    only ``h0.gate`` is analog?") without inventing another policy name.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; choose from {POLICIES}")
    analog_layers = set(analog_layers or ())
    digital_layers = set(digital_layers or ())
    overlap = analog_layers & digital_layers
    if overlap:
        raise ValueError(f"layers in both override sets: {sorted(overlap)}")

    placements: dict[str, Placement] = {}
    notes: list[str] = []

    for sh in shapes:
        role = _role(sh.name)
        macs = sh.macs
        too_wide = max(sh.in_features, sh.out_features) > analog_dim

        if sh.name in analog_layers:
            backend = SPLIT if too_wide else ANALOG
            why = "explicit override: analog"
        elif sh.name in digital_layers:
            backend = DIGITAL
            why = "explicit override: digital"
        elif policy == "energy":
            backend = SPLIT if too_wide else ANALOG
            why = "energy policy: every matmul on the crossbar"
        elif policy == "balanced":
            if role in ("gate", "up", "down"):
                backend = SPLIT if too_wide else ANALOG
                why = _FFN_RATIONALE[role]
            else:
                backend = DIGITAL
                why = _PRECISION_CRITICAL_ROLE.get(role, "not an FFN matmul")
        else:  # accuracy
            if role in ("gate", "up", "down"):
                backend = SPLIT if too_wide else ANALOG
                why = _FFN_RATIONALE[role]
            else:
                backend = DIGITAL
                why = _PRECISION_CRITICAL_ROLE.get(role, "not an FFN matmul")

        placements[sh.name] = Placement(
            layer=sh.name,
            role=role,
            backend=backend,
            rationale=why,
            macs=macs,
            out_features=sh.out_features,
            in_features=sh.in_features,
        )
        if too_wide and backend in (ANALOG, SPLIT):
            notes.append(
                f"{sh.name}: {max(sh.in_features, sh.out_features)} > analog_dim "
                f"{analog_dim}; analog backend must tile it"
            )

    if policy in ("accuracy", "balanced"):
        n_ffn = sum(1 for p in placements.values() if p.role in ("gate", "up", "down"))
        n_tot = len(placements)
        notes.append(
            f"{n_ffn}/{n_tot} linear ops on the crossbar "
            f"({sum(p.macs for p in placements.values() if p.is_analog) / max(1, sum(p.macs for p in placements.values())):.1%} of MACs)"
        )
    return PlacementPlan(policy, placements, analog_dim, notes)
