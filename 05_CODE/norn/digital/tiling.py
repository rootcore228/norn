"""Tiling a linear layer onto a fixed array of MAC tiles.

Geometry
========
A Norn linear layer is ``y = x @ W.T`` with ``W : (N, K)`` (PyTorch orientation,
contract §2).  A physical tile stores a *transposed* block
``G = W.T : (K, N)``; row ``k`` is driven by ``x[k]`` and column ``n`` produces
``y[n]``.  `prepare_tiles` is the only place in the code base that performs that
transpose: it takes ``W`` and stores, for every tile,

    G_tile[r, c] = code(W[n0 + c, k0 + r])          # (rows x cols), rows index K

so that a tile matvec is

    acc[b, c] = sum_r x_codes[b, k0 + r] * G_tile[r, c]

and the tile's output columns map to output features ``n0 .. n0+cols-1``.  Any
code that multiplies ``W`` directly instead of ``G`` would transpose the layer
and still "work" numerically on square matrices — which is exactly the bug this
module's tests exist to catch, using non-square shapes.

Padding
=======
Real arrays are square-ish powers of two (128x128, 64x64); transformer shapes are
not (K=768, 1000, 4096; N=768, 3072, 11008).  When a dimension is not divisible
by the tile dimension the edge tile is *padded with zero codes*, which is free in
silicon (a zero code contributes zero current) but wastes MAC slots, SRAM rows
and — for the analog path — ADC conversions.  `MapReport.padding_waste` measures
that cost precisely:

    padded_macs = ceil(K/rows)*rows * ceil(N/cols)*cols
    efficiency  = K*N / (padded_macs * n_tiles)     (== useful / padded)

The K padding must also be reflected in the activation code vector (zeros past
K) which is what `tile_matvec` does when the tile's row count exceeds the
available activation length.

Accumulator width per tile
==========================
`TileConfig.validate` checks that ``acc_bits`` is wide enough for the *tile's*
K (``rows``) and the declared formats, using `norn.digital.mac.bits_needed`.  A
design that uses a narrow accumulator because the whole-layer K "fits" is wrong:
the accumulator is per-tile and only ever sees ``rows`` terms at a time.  This
is the one place where tiling *helps* precision, and it is why a 32x32 INT8 tile
with a 16-bit accumulator is a legitimate part (needs 8+8-2+5+1 = 20 bits, so
actually no — see `TileConfig.required_acc_bits`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from norn.core.contracts import QuantSpec
from norn.digital.mac import AccumulatorResult, bits_needed, mac_array_full
from norn.digital.quant import QuantCalibration

__all__ = [
    "TileConfig",
    "WeightTile",
    "MapReport",
    "prepare_tiles",
    "tile_matvec",
    "tile_matvec_full",
    "map_linear",
    "map_shape",
    "TileMap",
    "tile_layer",
]


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TileConfig:
    """Physical tile geometry and formats.

    ``rows``
        K-extent of one tile (input rows, driven by activations).
    ``cols``
        N-extent of one tile (output columns, one ADC/serialiser each).
    ``weight_bits`` / ``act_bits``
        Code widths of the stored weight and the incoming activation.
    ``acc_bits``
        Accumulator width *inside the tile*.  Checked against
        `required_acc_bits`, not assumed.
    ``bit_serial_group``
        Weight bits consumed per pass (1 or 2 for a bit-serial datapath, or
        ``weight_bits`` for a parallel multiplier).  Only used for cost.
    ``clock_hz``
        Tile clock; used by the scheduler, not by the arithmetic.
    ``cycles_per_matvec_per_col``
        Optional override of the pipeline model; ``None`` derives it.
    """

    rows: int = 128
    cols: int = 128
    weight_bits: int = 8
    act_bits: int = 8
    acc_bits: int = 32
    bit_serial_group: int | None = None
    clock_hz: float = 1.0e9
    cycles_per_matvec_per_col: float | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        for name in ("rows", "cols"):
            v = getattr(self, name)
            if not isinstance(v, int) or v < 1:
                raise ValueError(f"TileConfig.{name} must be a positive int, got {v!r}")
        if not 2 <= self.weight_bits <= 32:
            raise ValueError(f"weight_bits={self.weight_bits} unsupported")
        if not 2 <= self.act_bits <= 32:
            raise ValueError(f"act_bits={self.act_bits} unsupported")
        if not 8 <= self.acc_bits <= 64:
            raise ValueError(f"acc_bits={self.acc_bits} unsupported")
        if self.acc_bits < self.required_acc_bits:
            raise ValueError(
                f"acc_bits={self.acc_bits} is too narrow for rows={self.rows}, "
                f"{self.act_bits}x{self.weight_bits}-bit codes: need "
                f"{self.required_acc_bits} bits ({self.accumulator_note()})"
            )
        if self.bit_serial_group is not None and not 1 <= self.bit_serial_group <= self.weight_bits:
            raise ValueError("bit_serial_group must be in [1, weight_bits]")
        if not np.isfinite(self.clock_hz) or self.clock_hz <= 0.0:
            raise ValueError("clock_hz must be positive and finite")

    @property
    def required_acc_bits(self) -> int:
        """Width that provably cannot overflow for one tile's K = ``rows``."""
        return bits_needed(self.rows, self.act_bits, self.weight_bits)

    def accumulator_note(self) -> str:
        return (
            f"bits_needed = {self.act_bits} + {self.weight_bits} - 2 + "
            f"ceil(log2 {self.rows}) + 1 = {self.required_acc_bits}"
        )

    @property
    def macs_per_tile(self) -> int:
        return self.rows * self.cols

    @property
    def weight_bytes_per_tile(self) -> float:
        return self.rows * self.cols * self.weight_bits / 8.0

    @property
    def passes(self) -> int:
        g = self.bit_serial_group if self.bit_serial_group is not None else self.weight_bits
        return -(-self.weight_bits // g)

    def to_dict(self) -> dict[str, int | float | None]:
        return {
            "rows": self.rows,
            "cols": self.cols,
            "weight_bits": self.weight_bits,
            "act_bits": self.act_bits,
            "acc_bits": self.acc_bits,
            "required_acc_bits": self.required_acc_bits,
            "bit_serial_group": self.bit_serial_group,
            "passes": self.passes,
            "clock_hz": self.clock_hz,
        }


@dataclass(frozen=True)
class WeightTile:
    """One physical tile: transposed weight codes plus placement metadata.

    ``g_codes`` is ``(cfg.rows, cfg.cols)`` int32 and holds ``G = W.T`` codes:
    ``g_codes[r, c]`` is the weight connecting input ``k0 + r`` to output
    ``n0 + c``.  Rows/cols past the true K/N are zero (padding).
    """

    g_codes: np.ndarray
    scale: np.ndarray  # per-output-channel scale, length cols (padded entries = 1.0)
    row_start: int
    col_start: int
    valid_rows: int  # true K extent of this tile
    valid_cols: int  # true N extent of this tile
    cfg: TileConfig
    layer: str = ""

    @property
    def k0(self) -> int:
        return self.row_start

    @property
    def n0(self) -> int:
        return self.col_start

    @property
    def useful_macs(self) -> int:
        return self.valid_rows * self.valid_cols

    @property
    def padded_macs(self) -> int:
        return self.cfg.rows * self.cfg.cols

    @property
    def padding_waste(self) -> int:
        return self.padded_macs - self.useful_macs

    @property
    def occupancy(self) -> float:
        return self.useful_macs / self.padded_macs

    def real_weights(self) -> np.ndarray:
        """Dequantised ``(cols, rows)`` block in *original* W orientation.

        Convenience for tests and reports; the datapath never calls this.
        """
        g = self.g_codes.astype(np.float64) * np.asarray(self.scale, np.float64)[None, :]
        return np.ascontiguousarray(g[: self.valid_rows, : self.valid_cols].T)

    def to_dict(self) -> dict[str, object]:
        return {
            "layer": self.layer,
            "k0": self.k0,
            "n0": self.n0,
            "valid_rows": self.valid_rows,
            "valid_cols": self.valid_cols,
            "useful_macs": self.useful_macs,
            "padded_macs": self.padded_macs,
            "occupancy": self.occupancy,
        }


# --------------------------------------------------------------------------- #
# Tiling
# --------------------------------------------------------------------------- #
def _tile_grid(k: int, n: int, cfg: TileConfig) -> tuple[int, int]:
    return -(-k // cfg.rows), -(-n // cfg.cols)


def prepare_tiles(
    W,
    cfg: TileConfig,
    *,
    calibration: QuantCalibration | None = None,
    layer: str = "",
) -> list[WeightTile]:
    """Quantise ``W : (N, K)`` and split it into transposed tiles.

    ``W[n, k]`` is the weight from input ``k`` to output ``n``.  The returned
    tiles store ``G = W.T`` with per-output-channel scales (one scale per column,
    i.e. per output feature — the hardware default, contract §3).

    Parameters
    ----------
    calibration
        Optional pre-computed calibration.  Its axis must be 0 so that the scale
        is per output channel; a per-tensor calibration is broadcast to every
        column and recorded as such, which the report distinguishes.
    """
    w = np.asarray(W, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f"prepare_tiles expects W:(N,K), got shape {w.shape}")
    n, k = w.shape
    cfg.validate()

    if calibration is None:
        calibration = QuantCalibration.from_tensor(w, cfg.weight_bits, axis=0)
    if calibration.spec.bits != cfg.weight_bits:
        raise ValueError(
            f"calibration is {calibration.spec.bits}-bit but TileConfig asks for {cfg.weight_bits}"
        )

    spec = QuantSpec(bits=cfg.weight_bits, axis=0)
    wq = calibration.quantize(w)  # (N, K) int32 codes
    scales = np.asarray(wq.scale, dtype=np.float64)
    if scales.ndim == 0:
        scales = np.full(n, float(scales), dtype=np.float64)

    nr, nc = _tile_grid(k, n, cfg)
    tiles: list[WeightTile] = []
    # Precompute the transposed code matrix once: G[k, n] = W[n, k].
    g_all = np.ascontiguousarray(wq.codes.T)  # (K, N)
    for ti in range(nr):
        k0 = ti * cfg.rows
        vr = min(cfg.rows, k - k0)
        for tj in range(nc):
            n0 = tj * cfg.cols
            vc = min(cfg.cols, n - n0)
            g = np.zeros((cfg.rows, cfg.cols), dtype=np.int32)
            # Copy the valid block; the rest stays zero (padded rows/cols).
            g[:vr, :vc] = g_all[k0:k0 + vr, n0:n0 + vc]
            s = np.ones(cfg.cols, dtype=np.float64)
            s[:vc] = scales[n0:n0 + vc]
            tiles.append(
                WeightTile(
                    g_codes=g,
                    scale=s,
                    row_start=k0,
                    col_start=n0,
                    valid_rows=vr,
                    valid_cols=vc,
                    cfg=cfg,
                    layer=layer,
                )
            )
    return tiles


def _activation_codes(x_codes: np.ndarray, tile: WeightTile) -> np.ndarray:
    """Slice/pad activations to the tile's K extent.

    Padding rows are zero, so padded MACs contribute nothing; they still cost a
    cycle, which is what `MapReport` accounts for.
    """
    xc = np.asarray(x_codes)
    if xc.ndim != 2:
        raise ValueError("activation codes must be (B, K)")
    k0 = tile.row_start
    need = tile.cfg.rows
    out = np.zeros((xc.shape[0], need), dtype=np.int64)
    avail = max(0, min(need, xc.shape[1] - k0))
    if avail:
        out[:, :avail] = xc[:, k0:k0 + avail]
    return out


def tile_matvec_full(tile: WeightTile, x_codes) -> AccumulatorResult:
    """One tile's integer accumulation, with the overflow mask.

    ``x_codes``: ``(B, K)`` int codes for the whole layer (the tile slices its
    own K window) or ``(B, rows)`` already sliced for this tile.
    """
    xc = np.asarray(x_codes)
    if xc.ndim == 1:
        xc = xc[None, :]
    if xc.shape[1] != tile.cfg.rows:
        xc = _activation_codes(xc, tile)
    return mac_array_full(
        xc,
        tile.g_codes.T,  # mac_array is (B,K)x(N,K); our tile stores G:(K,N)
        acc_bits=tile.cfg.acc_bits,
        act_bits=tile.cfg.act_bits,
        weight_bits=tile.cfg.weight_bits,
    )


def tile_matvec(tile: WeightTile, x_codes) -> np.ndarray:
    """Tile output codes ``(B, cols)`` int32, saturated to the tile accumulator."""
    return tile_matvec_full(tile, x_codes).saturated


# --------------------------------------------------------------------------- #
# Whole-layer map
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MapReport:
    """Cost of mapping one layer onto `cfg` tiles.

    ``efficiency`` is the tiling efficiency the contract asks for:
    ``useful_macs / padded_macs`` aggregated over the layer.  ``weight_bytes``
    is the *stored* weight traffic (padded, at the declared width), and
    ``ideal_weight_bytes`` is what an untransposed dense array would need.
    """

    layer: str
    k: int
    n: int
    cfg: TileConfig
    n_tiles: int
    tile_rows: int
    tile_cols: int
    padded_k: int
    padded_n: int
    useful_macs: int
    padded_macs: int
    weight_bytes: float
    ideal_weight_bytes: float
    per_tile_occupancy: tuple[float, ...] = ()

    @property
    def efficiency(self) -> float:
        return self.useful_macs / self.padded_macs if self.padded_macs else 1.0

    @property
    def padding_waste(self) -> int:
        return self.padded_macs - self.useful_macs

    @property
    def padding_overhead_bytes(self) -> float:
        return self.weight_bytes - self.ideal_weight_bytes

    def to_dict(self) -> dict[str, object]:
        return {
            "layer": self.layer,
            "k": self.k,
            "n": self.n,
            "tile_rows": self.tile_rows,
            "tile_cols": self.tile_cols,
            "n_tiles": self.n_tiles,
            "grid": [self.tile_rows, self.tile_cols],
            "padded_k": self.padded_k,
            "padded_n": self.padded_n,
            "useful_macs": self.useful_macs,
            "padded_macs": self.padded_macs,
            "efficiency": self.efficiency,
            "padding_waste_macs": self.padding_waste,
            "weight_bytes": self.weight_bytes,
            "ideal_weight_bytes": self.ideal_weight_bytes,
            "padding_overhead_bytes": self.padding_overhead_bytes,
        }


def map_linear(W, cfg: TileConfig, *, layer: str = "") -> MapReport:
    """Quantify the tiling cost of ``W`` without keeping the tile codes.

    Use this for area/energy studies where you do not need the payload.  The
    arithmetic is identical to `prepare_tiles` (which this function's numbers are
    cross-checked against in the tests).
    """
    w = np.asarray(W)
    if w.ndim != 2:
        raise ValueError("map_linear expects W:(N,K)")
    return map_shape(w.shape[0], w.shape[1], cfg, layer=layer)


def map_shape(n: int, k: int, cfg: TileConfig, *, layer: str = "") -> MapReport:
    """`map_linear` from dimensions alone, for layers too large to allocate.

    A real transformer layer is 11008x4096 = 180 MB in float64; an experiment that
    enumerates dozens of shapes cannot materialise them all.  The tiling cost is a
    pure function of ``(n, k, cfg)``, so this is the entry point experiments use
    and there is exactly one formula behind both paths.
    """
    if n < 1 or k < 1:
        raise ValueError("n and k must be >= 1")
    cfg.validate()
    nr, nc = _tile_grid(k, n, cfg)
    useful = k * n
    padded = nr * cfg.rows * nc * cfg.cols
    return MapReport(
        layer=layer,
        k=k,
        n=n,
        cfg=cfg,
        n_tiles=nr * nc,
        tile_rows=nr,
        tile_cols=nc,
        padded_k=nr * cfg.rows,
        padded_n=nc * cfg.cols,
        useful_macs=useful,
        padded_macs=padded,
        weight_bytes=padded * cfg.weight_bits / 8.0,
        ideal_weight_bytes=useful * cfg.weight_bits / 8.0,
        per_tile_occupancy=(),
    )


@dataclass
class TileMap:
    """Prepared tiles plus the map report for one layer."""

    layer: str
    shape: tuple[int, int]  # (N, K)
    cfg: TileConfig
    tiles: list[WeightTile]
    report: MapReport
    weight_spec: QuantSpec = field(default_factory=lambda: QuantSpec(8, axis=0))

    def run(self, x_codes) -> tuple[np.ndarray, np.ndarray]:
        """Accumulate every tile into ``(B, N)`` exact int64 and overflow mask.

        Tiles whose column block is padding still return code lanes; the caller
        drops them via `n0 + valid_cols`.  This is the reference implementation
        the backend uses; the scheduler adds timing around it.

        Row-tiles (different ``k0``, same ``n0``) are *partial* sums along K, so
        they accumulate into the same output lanes.  Column-tiles are disjoint.
        Getting this wrong (overwriting instead of accumulating) silently
        returns the last K-block's contribution -- which is exactly the class of
        bug the orientation tests in tests/unit/test_digital_tiling.py exist to
        catch.
        """
        xc = np.asarray(x_codes)
        if xc.ndim == 1:
            xc = xc[None, :]
        if xc.shape[1] != self.shape[1]:
            raise ValueError(f"x has K={xc.shape[1]}, layer K={self.shape[1]}")
        out = np.zeros((xc.shape[0], self.shape[0]), dtype=np.int64)
        ovf = np.zeros((xc.shape[0], self.shape[0]), dtype=bool)
        for t in self.tiles:
            res = tile_matvec_full(t, xc)
            c1 = t.n0 + t.valid_cols
            out[:, t.n0:c1] += res.values[:, : t.valid_cols]
            ovf[:, t.n0:c1] |= res.overflowed[:, : t.valid_cols]
        return out, ovf


def tile_layer(W, cfg: TileConfig, *, calibration=None, layer: str = "") -> TileMap:
    """`prepare_tiles` + `map_linear` + the weight spec, in one call."""
    w = np.asarray(W, dtype=np.float64)
    tiles = prepare_tiles(w, cfg, calibration=calibration, layer=layer)
    rep = map_linear(w, cfg, layer=layer)
    return TileMap(
        layer=layer,
        shape=(w.shape[0], w.shape[1]),
        cfg=cfg,
        tiles=tiles,
        report=rep,
        weight_spec=QuantSpec(bits=cfg.weight_bits, axis=0),
    )
