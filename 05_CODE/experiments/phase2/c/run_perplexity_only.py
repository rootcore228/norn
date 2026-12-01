#!/usr/bin/env python
"""Re-run only the perplexity stage and keep the result under a private name.

Two agents have been writing into `experiments/phase2/c/raw_data/`.  The
canonical `perplexity.json` was overwritten once by
`run_analog_llm_validation.py` (a different, injection-based measurement).  This
script runs agent C's measured perplexity and stores it as
`c_perplexity.json`, leaving whatever the other writer produced in place so no
evidence is destroyed either way.

`run_all.py` does the same thing for every experiment through
`common.write_json`, which now writes both `<name>` and `c_<name>`.

Run::

    cd /home/meth/norn && ./py experiments/phase2/c/run_perplexity_only.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import run_perplexity  # noqa: E402

RAW = HERE / "raw_data"


def main() -> int:
    rc = run_perplexity.main()
    p = RAW / "perplexity.json"
    if p.exists():
        d = json.loads(p.read_text())
        if d.get("experiment") == "phase2_perplexity":
            shutil.copyfile(p, RAW / "c_perplexity.json")
            print(f"kept agent-C copy at {RAW / 'c_perplexity.json'}")
        else:
            print(
                f"WARNING: {p} now holds {d.get('experiment')!r}, "
                "not agent C's measurement"
            )
            return 2
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
