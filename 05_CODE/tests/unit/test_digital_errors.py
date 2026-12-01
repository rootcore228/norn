"""The error contract: codes, sticky first-fault latching, saturation, boundary.

The design decisions these tests pin down:

* saturation is a **status bit**, never an error code — a saturated accumulator
  is legal arithmetic (``50_FPGA.md`` §2.9);
* ``error_code_o`` is sticky and **first-wins** (property F4 of the verification
  ladder), while every later fault is still recorded in the event history;
* ``clear_error`` is explicit — a status register that clears on read loses the
  event between the read and the handler;
* the ADC path may legitimately deliver ``-128``, the activation/weight path may
  not (the quantiser is symmetric), and the boundary checker is the one place
  where that asymmetry is expressed.
"""

from __future__ import annotations

import numpy as np
import pytest

from norn.digital.errors import (
    ERROR_CODE_BITS,
    RTL_ERROR_CODES,
    BoundaryCheck,
    ErrorCode,
    ErrorEvent,
    ErrorLatch,
    NarrowingResult,
    NornDigitalError,
    check_boundary,
    check_parity,
    clip_accumulator,
    detect_nonfinite,
    first_fault,
    is_finite_scalar,
    narrow_codes,
    parity_of,
    require_codes,
    saturation_from_accumulator,
)


# --------------------------------------------------------------------------- #
# Codes
# --------------------------------------------------------------------------- #
def test_rtl_codes_are_exactly_the_specification_numbers() -> None:
    assert [(int(c), c.name) for c in RTL_ERROR_CODES] == [
        (0, "NONE"), (1, "NO_COEFFS"), (2, "ADC_OVERRUN"), (3, "START_WHILE_BUSY"),
        (4, "BAD_COEFF"), (5, "ROW_COUNT"), (6, "BITSERIAL_CONFLICT"),
    ]


def test_software_codes_extend_the_same_port() -> None:
    assert int(ErrorCode.PROTOCOL_VIOLATION) == 7
    assert int(ErrorCode.INVALID_DATA) == 8
    assert int(ErrorCode.PARITY) == 9
    assert ERROR_CODE_BITS == 4
    assert max(int(c) for c in ErrorCode) < (1 << ERROR_CODE_BITS)


def test_error_code_name_is_its_str() -> None:
    assert str(ErrorCode.ADC_OVERRUN) == "ADC_OVERRUN"


def test_norn_digital_error_carries_the_code() -> None:
    exc = NornDigitalError(ErrorCode.BAD_COEFF, "m0 too wide")
    assert exc.code is ErrorCode.BAD_COEFF
    assert exc.detail == "m0 too wide"
    assert exc.error_o is True
    assert "BAD_COEFF: m0 too wide" in str(exc)
    assert NornDigitalError(ErrorCode.NONE).error_o is False
    assert str(NornDigitalError(ErrorCode.NONE)) == "NONE"


def test_error_event_to_dict() -> None:
    e = ErrorEvent(ErrorCode.ROW_COUNT, cycle=17, detail="row 40")
    assert e.to_dict() == {"code": 5, "name": "ROW_COUNT",
                           "cycle": 17, "detail": "row 40"}


# --------------------------------------------------------------------------- #
# Saturation
# --------------------------------------------------------------------------- #
def test_clip_accumulator_uses_the_asymmetric_register_range() -> None:
    res = clip_accumulator(np.array([0, 1, -(1 << 31), (1 << 31) - 1,
                                     (1 << 31), -(1 << 31) - 1]), 32)
    assert res.values.tolist() == [0, 1, -(1 << 31), (1 << 31) - 1,
                                   (1 << 31) - 1, -(1 << 31)]
    assert res.saturated.tolist() == [False, False, False, False, True, True]
    assert res.n_positive == 1
    assert res.n_negative == 1
    assert res.any_saturated is True
    assert res.column_mask == 0b110000


def test_clip_accumulator_survives_int64_extremes() -> None:
    res = clip_accumulator(np.array([np.iinfo(np.int64).max,
                                     np.iinfo(np.int64).min]), 32)
    assert res.values.tolist() == [(1 << 31) - 1, -(1 << 31)]
    assert res.saturated.all()


def test_narrow_codes_is_rne_then_symmetric_clamp() -> None:
    res = narrow_codes(np.array([0.5, 1.5, 2.5, -0.5, -1.5, 127.4, 128.0, -128.0]), 8)
    # RNE: .5 ties go to even; the clamp is symmetric at +-127 (no -128 code).
    assert res.values.tolist() == [0, 2, 2, 0, -2, 127, 127, -127]
    assert res.saturated.tolist() == [False, False, False, False, False,
                                      False, True, True]
    assert res.n_positive == 1
    assert res.n_negative == 1


def test_narrow_codes_rejects_non_finite_input() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        narrow_codes(np.array([1.0, np.nan]), 8)


@pytest.mark.parametrize("bits", [0, 1, 33, 64])
def test_narrow_codes_bounds(bits: int) -> None:
    with pytest.raises(ValueError, match="outside modelled range"):
        narrow_codes(np.zeros(1), bits)


@pytest.mark.parametrize("bits", [7, 65])
def test_clip_accumulator_bounds(bits: int) -> None:
    with pytest.raises(ValueError, match="outside modelled range"):
        clip_accumulator(np.zeros(1), bits)


def test_narrowing_result_to_dict() -> None:
    d = narrow_codes(np.array([0.0, 500.0]), 8).to_dict()
    assert d["bits"] == 8
    assert d["lanes"] == 2
    assert d["n_positive"] == 1
    assert d["saturation_fraction"] == 0.5
    assert d["column_mask"] == 0b10


def test_narrowing_result_on_empty_input() -> None:
    res = narrow_codes(np.zeros(0), 8)
    assert isinstance(res, NarrowingResult)
    assert res.saturation_fraction == 0.0
    assert res.any_saturated is False
    assert res.column_mask == 0


# --------------------------------------------------------------------------- #
# Boundary: non-finite and range
# --------------------------------------------------------------------------- #
def test_detect_nonfinite() -> None:
    a = np.array([1.0, np.nan, np.inf, -np.inf, 0.0])
    assert detect_nonfinite(a).tolist() == [False, True, True, True, False]
    assert not detect_nonfinite(np.arange(3)).any()


def test_check_boundary_flags_nan_as_invalid_data() -> None:
    res = check_boundary(np.array([0.0, np.nan]))
    assert res.ok is False
    assert res.code is ErrorCode.INVALID_DATA
    assert res.n_nonfinite == 1
    assert "non-finite" in res.detail


def test_check_boundary_accepts_legal_codes_and_reports_the_range() -> None:
    res = check_boundary(np.array([-127, 0, 127]), 8, allow_twos_complement_min=False)
    assert res.ok is True
    assert res.code is ErrorCode.NONE
    assert res.observed_min == -127
    assert res.observed_max == 127


def test_adc_path_may_emit_minus_128_but_the_weight_path_may_not() -> None:
    adc = check_boundary(np.array([-128, 0, 127]), 8, allow_twos_complement_min=True)
    assert adc.ok is True
    weights = check_boundary(np.array([-128, 0, 127]), 8,
                             allow_twos_complement_min=False)
    assert weights.ok is False
    assert weights.n_out_of_range == 1
    assert "outside [-127,127]" in weights.detail


def test_check_boundary_rejects_out_of_range_integers() -> None:
    res = check_boundary(np.array([0, 200]), 8)
    assert res.ok is False
    assert res.n_out_of_range == 1
    assert res.observed_max == 200


def test_check_boundary_rounds_float_payloads() -> None:
    res = check_boundary(np.array([1.4, 2.6, -0.5]), 8)
    assert res.ok is True
    assert res.observed_min == 0
    assert res.observed_max == 3


def test_check_boundary_on_empty_input() -> None:
    res = check_boundary(np.zeros(0), 8)
    assert res.ok is True
    assert res.observed_min is None and res.observed_max is None


def test_boundary_check_to_dict() -> None:
    d = BoundaryCheck(ok=False, code=ErrorCode.PARITY, n_out_of_range=2,
                      observed_min=-9, observed_max=9, detail="x").to_dict()
    assert d["ok"] is False
    assert d["code"] == 9
    assert d["name"] == "PARITY"
    assert d["n_out_of_range"] == 2


# --------------------------------------------------------------------------- #
# Parity
# --------------------------------------------------------------------------- #
def test_parity_counts_set_bits_across_words() -> None:
    assert parity_of(np.array([0, 0]), 8) == 0
    assert parity_of(np.array([1]), 8) == 1
    assert parity_of(np.array([1, 2]), 8) == 0
    assert parity_of(np.array([1, 2, 4]), 8) == 1
    assert parity_of(np.array([255]), 8) == 0   # eight set bits


def test_parity_treats_signed_codes_as_their_stored_word() -> None:
    assert parity_of(np.array([-1]), 8) == 0    # 0xFF, eight bits
    assert parity_of(np.array([-2]), 8) == 1    # 0xFE, seven bits


def test_parity_rejects_codes_outside_the_word() -> None:
    with pytest.raises(ValueError, match="word range"):
        parity_of(np.array([256]), 8)
    with pytest.raises(ValueError, match="word range"):
        parity_of(np.array([-129]), 8)
    with pytest.raises(ValueError, match="bits must be >= 1"):
        parity_of(np.array([0]), 0)


def test_check_parity_compares() -> None:
    assert check_parity(np.array([1, 2]), 0) is True
    assert check_parity(np.array([1, 2]), 1) is False
    with pytest.raises(ValueError, match="0 or 1"):
        check_parity(np.array([1]), 2)


# --------------------------------------------------------------------------- #
# The latch
# --------------------------------------------------------------------------- #
def test_fresh_latch_is_clean() -> None:
    latch = ErrorLatch()
    assert latch.error_code is ErrorCode.NONE
    assert latch.error is False
    assert latch.error_o is False
    assert latch.status_ovf == 0
    assert latch.n_events == 0
    assert latch.fault_codes() == []


def test_first_fault_wins_and_later_faults_are_recorded() -> None:
    latch = ErrorLatch()
    assert latch.raise_error(ErrorCode.ADC_OVERRUN, cycle=3) is True
    assert latch.error_code is ErrorCode.ADC_OVERRUN
    assert latch.raise_error(ErrorCode.ROW_COUNT, cycle=9) is False
    assert latch.error_code is ErrorCode.ADC_OVERRUN   # unchanged: F4
    assert latch.n_events == 2
    assert latch.fault_codes() == [int(ErrorCode.ADC_OVERRUN), int(ErrorCode.ROW_COUNT)]


def test_raising_none_does_not_erase_an_error() -> None:
    latch = ErrorLatch()
    latch.raise_error(ErrorCode.BAD_COEFF)
    assert latch.raise_error(ErrorCode.NONE) is False
    assert latch.error_code is ErrorCode.BAD_COEFF
    assert latch.n_events == 1


def test_raise_error_accepts_plain_ints() -> None:
    latch = ErrorLatch()
    assert latch.raise_error(2) is True
    assert latch.error_code is ErrorCode.ADC_OVERRUN


def test_saturation_never_sets_an_error_code() -> None:
    latch = ErrorLatch()
    new = latch.set_saturation(0b1010)
    assert new == 0b1010
    assert latch.status_ovf == 0b1010
    assert latch.error_code is ErrorCode.NONE
    assert latch.error is False
    assert latch.saturation_columns == {1, 3}
    # Sticky: the same mask adds nothing new.
    assert latch.set_saturation(0b1010) == 0
    assert latch.set_saturation(0b0011) == 0b0001
    assert latch.status_ovf == 0b1011


def test_saturation_mask_must_be_non_negative() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        ErrorLatch().set_saturation(-1)


def test_observe_narrowing_folds_a_result_with_a_column_offset() -> None:
    latch = ErrorLatch()
    res = narrow_codes(np.array([0.0, 999.0]), 8)
    assert latch.observe_narrowing(res, cycle=4) == 0b10
    assert latch.observe_narrowing(res, column_base=8) == 1 << 9
    assert latch.status_ovf == 0b1000000010
    assert latch.error_code is ErrorCode.NONE


def test_observe_narrowing_rejects_a_negative_base() -> None:
    with pytest.raises(ValueError, match="column_base"):
        ErrorLatch().observe_narrowing(narrow_codes(np.array([0.0]), 8), column_base=-1)


def test_observe_boundary_raises_only_on_failure() -> None:
    latch = ErrorLatch()
    ok = check_boundary(np.array([1, 2]), 8)
    assert latch.observe_boundary(ok) is False
    bad = check_boundary(np.array([np.inf]), 8)
    assert latch.observe_boundary(bad, cycle=11) is True
    assert latch.error_code is ErrorCode.INVALID_DATA
    assert latch.n_invalid_data == 1
    assert latch.events[-1].cycle == 11


def test_counters_for_parity_and_invalid_data() -> None:
    latch = ErrorLatch()
    latch.raise_error(ErrorCode.PARITY)
    latch.raise_error(ErrorCode.PARITY)
    latch.raise_error(ErrorCode.INVALID_DATA)
    assert latch.n_parity_errors == 2
    assert latch.n_invalid_data == 1
    assert latch.error_code is ErrorCode.PARITY


def test_clear_error_unlatches_the_port_but_keeps_the_history() -> None:
    latch = ErrorLatch()
    latch.raise_error(ErrorCode.NO_COEFFS, cycle=1)
    latch.set_saturation(0b1)
    latch.clear_error()
    assert latch.error_code is ErrorCode.NONE
    assert latch.error is False
    assert latch.status_ovf == 0
    assert latch.saturation_columns == set()
    assert latch.n_events == 2          # audit trail survives
    # A new fault after the clear is a new first fault.
    assert latch.raise_error(ErrorCode.ROW_COUNT) is True
    assert latch.error_code is ErrorCode.ROW_COUNT


def test_reset_erases_everything() -> None:
    latch = ErrorLatch()
    latch.raise_error(ErrorCode.ADC_OVERRUN, cycle=1)
    latch.raise_error(ErrorCode.PARITY)
    latch.set_saturation(0b11)
    latch.reset()
    assert latch.error_code is ErrorCode.NONE
    assert latch.status_ovf == 0
    assert latch.events == []
    assert latch.n_parity_errors == 0
    assert latch.n_invalid_data == 0


def test_latch_to_dict() -> None:
    latch = ErrorLatch()
    latch.raise_error(ErrorCode.ROW_COUNT, cycle=5, detail="row 33")
    latch.set_saturation(0b101)
    d = latch.to_dict()
    assert d["error_o"] is True
    assert d["error_code"] == 5
    assert d["error_name"] == "ROW_COUNT"
    assert d["status_ovf"] == 0b101
    assert d["saturation_columns"] == [0, 2]
    assert d["n_events"] == 2
    assert d["fault_codes"] == [5]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def test_require_codes_raises_for_a_symmetric_violation() -> None:
    require_codes(np.array([-127, 0, 127]), 8)
    with pytest.raises(NornDigitalError) as excinfo:
        require_codes(np.array([-128]), 8, what="weight codes")
    assert excinfo.value.code is ErrorCode.INVALID_DATA
    assert "weight codes" in str(excinfo.value)


def test_require_codes_raises_for_non_finite() -> None:
    with pytest.raises(NornDigitalError, match="INVALID_DATA"):
        require_codes(np.array([np.nan]), 8)


def test_first_fault_skips_none() -> None:
    assert first_fault([]) is ErrorCode.NONE
    assert first_fault([ErrorCode.NONE, ErrorCode.NONE]) is ErrorCode.NONE
    assert first_fault([ErrorCode.NONE, ErrorCode.ROW_COUNT,
                        ErrorCode.BAD_COEFF]) is ErrorCode.ROW_COUNT


def test_saturation_from_accumulator_helper() -> None:
    latch = saturation_from_accumulator(np.array([0, 1 << 40]), 32)
    assert latch.status_ovf == 0b10
    assert latch.error_code is ErrorCode.NONE


def test_is_finite_scalar() -> None:
    assert is_finite_scalar(0) is True
    assert is_finite_scalar(-1.5) is True
    assert is_finite_scalar(float("nan")) is False
    assert is_finite_scalar(float("inf")) is False
    assert is_finite_scalar(True) is False
    assert is_finite_scalar("1") is False
    assert is_finite_scalar(None) is False
