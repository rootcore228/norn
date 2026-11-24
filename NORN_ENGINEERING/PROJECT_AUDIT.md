# Project Audit — map of the Norn project

**Agent A.** Read-only survey. Nothing outside `NORN_ENGINEERING/` was modified.

## 1. Four locations, one project

| path | size | role | notes |
|---|---|---|---|
| `/home/meth/NORN` | 50 MB | **ACTIVE** | phases 1–5, `NORN_NEXT`, `NORN_RESEARCH`, `NORN_ANKHDJET_EXPERIMENT` |
| `/home/meth/norn` | 1.5 GB | older working tree | holds the `.venv` that `05_CODE/py` points at |
| `/home/meth/norn_chip` | 1.1 GB | source data | `norn`, `norn1` (old K-8), `phase4`, `phase5` |
| `/home/meth/норн салах/NORN` | 44 MB | **broken copy** | symlinks became 45-byte text stubs |

**The symlink damage matters.** In the copy, these are regular files containing
a path, not directories:

```
05_CODE/phase4/data/          -> "/home/meth/norn_chip/phase4/data"
05_CODE/phase4/models/        -> "/home/meth/norn_chip/phase4/models"
05_CODE/phase5/raw_data/phase5 -> "/home/meth/NORN/04_EVIDENCE/phase5"
```

12 report files in that copy are likewise 37–47 byte pointers to
`/home/meth/NORN/03_REPORTS/*.md`. **The copy is not usable as a data source.**

## 2. Sources of truth

| what | where | verifiable by |
|---|---|---|
| evidence artefacts | `04_EVIDENCE/phase5/*.json` (82 files) | each report number traces here |
| claims register | `02_CLAIMS.md` | `verify_claims.py` |
| quantisation data | `04_EVIDENCE/phase5/a_per_format/` | per-window jsonl |
| golden vectors | `04_EVIDENCE/phase5/golden_32x32/` | sha256 in `manifest.json` |
| RTL | `NORN_NEXT/rtl/*.sv` (3 files) | `NORN_ENGINEERING/NORN_NEXT_COPY` |
| GPU energy (only MEASURED) | `04_EVIDENCE/phase5/gpu_energy_rtx_5060_laptop_gpu.json` | provenance field |

## 3. Duplicates and versions

| duplicate | resolution |
|---|---|
| `NORN_NEXT` in both `/home/meth/NORN` and the broken copy | the active one is authoritative; the copy's is byte-identical but its symlinks are dead |
| `Archive.zip` (181 KB), `07_WSL_4060_BENCH.zip` (556 KB) | older snapshots inside the active tree; not needed |
| `norn` and `norn1` under `norn_chip` | two revisions of the abandoned K-8 analog design; `99_OLD_K8/README.md` says do not cite |

## 4. What is complete vs incomplete

**Complete and reproducible:** quantisation sweep (720 windows), analog nodal
solver (validated on 6,750 circuits), GPU energy measurement, RTL tile
verification.

**Incomplete:** multi-model validation (blocked on RAM), analog test chip
(needs money), any system-level RTL, the model→schedule compiler.

**Was only in /tmp:** `dense_final.out` — the ternary catastrophe measurement.
Now rescued and hashed.

## 5. Git status

**None existed.** `git init` performed inside `NORN_ENGINEERING/` only. The
original trees remain untracked and unmodified.

## 6. Missing tooling at session start

`verilator`, `yosys`, `iverilog`, `sby`, `vivado`, `quartus` — all absent from
PATH. The first five come from `nix-shell`. **No FPGA board or programmer
exists**, which is why no hardware result appears anywhere in this work.
