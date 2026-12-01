# Finding P-003 — Two analog premise tests assert the wrong physics

**Severity: MEDIUM** (test defect, not a code defect — but a test that asserts false
physics is worse than no test, because it will block a correct refactor)
**Component:** `tests/physical/test_analog_is_not_matmul.py`
**Found by:** coordinator, investigating the red suite after A3's P-001 refactor
**Status:** OPEN — reported to A3 (test owner)

---

## Summary

Two assertions in A3's own premise suite encode a physically wrong expectation.
They currently fail, and the correct response is to **fix the tests**, not the
solver. The solver is right; the tests are wrong. This is recorded explicitly
because "make the red test green" is exactly how a correct implementation gets
broken to satisfy an incorrect test.

## Case 1 — `test_ir_drop_grows_with_wire_resistance`

The test asserts that **every** column current falls as row-wire resistance rises:

```python
for rr in (0.0, 0.5, 1.0, 2.0, 5.0, 10.0):
    cb = _uniform_crossbar(K, N, g, mode="physical", r_row=rr, r_col=0.0)
    sol = solve_nodal(cb, v)
    cur = float(sol.i_cols[0, 0])       # <-- column 0
    if prev is not None:
        assert cur < prev                # <-- fails: bit-identical
```

**Measured (K=N=8, g=2 µS, V=50 mV, r_col=0):**

| r_row (Ω) | i_col[0,0] (A) | i_col[0,7] (A) | drop along row |
|---|---|---|---|
| 0.0 | 7.999872e-07 | 7.999872e-07 | 0.00% |
| 0.5 | 7.999872e-07 | 7.999648e-07 | 0.00% |
| 1.0 | 7.999872e-07 | 7.999424e-07 | 0.01% |
| 2.0 | 7.999872e-07 | 7.998976e-07 | 0.01% |
| 5.0 | 7.999872e-07 | 7.997633e-07 | 0.03% |
| 10.0 | 7.999872e-07 | 7.995394e-07 | 0.06% |

**Why the solver is right.** Column 0 is the *first* tap on each row line, adjacent
to the row driver. The IR drop along a row is accumulated *before* each tap, so the
first tap sees the full driver voltage regardless of wire resistance. Its current is
therefore independent of `r_row` to machine precision. The drop grows along the row
and is largest at the far end — which is what the table shows, monotonically, in the
last column.

**Correct assertion.** Use the far column (`i_cols[0, -1]`), or the *sum* over all
columns, and assert strict monotone decrease there. Column 0 should be asserted
*constant* with `r_row`, which is a sharper test than the one it replaces: it proves
the driver boundary condition is applied exactly.

## Case 2 — sibling tests in the same file

`test_row_ladder_closed_form_matches_the_solver`,
`test_closed_form_predicts_the_current_error_of_a_wide_tile`,
`test_physical_mode_underestimates_a_positive_uniform_array`, and
`test_column_current_responds_to_the_solved_field_not_the_input_voltage` were all
red in the same run. At least the first of these is likely the same off-by-one-tap
confusion; the rest need individual diagnosis. They are listed here so they are not
silently "fixed" by loosening tolerance.

`test_solver_does_not_call_matmul_on_the_conductance_matrix` also fails. Note that
the coordinator has **independently implemented the same check correctly**
(`tests/premise/test_project_premises.py::test_analog_result_requires_the_linear_solver`
and `::test_analog_path_has_no_dense_matmul`), both green, using (a) an AST scan with
an explicit allowance registry and (b) trapping `scipy.sparse.linalg` so the analog
call must raise. **A monkeypatch of `numpy.ndarray.__matmul__` cannot work in
CPython** — special methods are looked up on the type and `ndarray` is an extension
type with frozen slots, so such a trap never fires and the test passes vacuously or
fails for the wrong reason. A3's version should either be deleted in favour of the
premise tests or rewritten using the sparse-solver trap.

## Why this is MEDIUM and not INFO

A test suite that fails for a correct implementation trains its maintainers to
distrust red. The next engineer will "fix" the solver. Then real IR drop disappears
and every analog number silently becomes a matmul — which is the exact failure mode
the entire project is built to prevent. A wrong premise test in *this* file is more
dangerous than a wrong premise test anywhere else in the repo.
