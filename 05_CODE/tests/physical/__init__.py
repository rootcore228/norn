"""Physical (electrical) tests: the analog path is an electrical network, not a matmul.

These tests are the scientific core of Norn's analog claim.  They divide into
three kinds, deliberately:

* **hand-computable** — 2x2 and 4x4 cases with the closed-form answer written out
  in the comments, so a sign or index error cannot hide behind a reference
  implementation;
* **self-consistency** — Kirchhoff's laws checked on the solution itself, which
  needs no reference at all;
* **differential** — comparison against the float64 oracle and against the 1D
  ladder closed form, which is what proves the electrical model is doing work.
"""
