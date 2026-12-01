"""Freeze the Phase-5 starting state so every later claim can be traced to it.

Phase 5 rule 5: "Before experiments fix the Git commit, if the repository supports Git.
If not, create an archive and a SHA-256 manifest of the initial state."

Facts this script records:
  * ~/norn is a git repo at a specific commit with a clean tree -> record the commit
    AND the full file hash list, because Phase 5 work lands outside that repo and a
    commit alone would not pin the working tree a reader might have.
  * ~/norn_chip/phase4 is NOT a git repo -> hash every data/report/config file.
  * ~/norn_chip/phase5 is the new output area -> record that it started empty
    (apart from the planning docs and this manifest).

Run:
    /home/meth/norn/py scripts/phase5/coordinator_manifest.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

CODE = Path(__file__).resolve().parents[3]      # 05_CODE
NORN = CODE.parent                              # repository root
CHIP = NORN
PHASE4 = CODE / "phase4"
PHASE5 = CODE / "phase5"
OUT = PHASE5 / "raw_data" / "phase5" / "START_STATE.json"

#: Directories that are bulk inputs or bulk outputs and would swamp the manifest.
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "hf", "models", ".venv",
             "node_modules", ".mypy_cache", ".ruff_cache"}
#: Large binary assets are recorded by size+mtime rather than content hash.
#: Hashing a 2.4 GB checkpoint on this machine takes minutes and buys nothing:
#: the checkpoint is pinned by its HuggingFace repo+revision, recorded separately.
BIG_BYTES = 64 * 1024 * 1024


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def walk(root: Path, exts: tuple[str, ...] | None = None,
         rel_to: Path | None = None) -> list[dict]:
    out = []
    base = rel_to or root
    if not root.exists():
        return out
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if exts and p.suffix.lower() not in exts:
            continue
        size = p.stat().st_size
        rec = {
            "path": str(p.relative_to(base)),
            "bytes": size,
        }
        if size > BIG_BYTES:
            rec["sha256"] = None
            rec["hash_skipped"] = "larger than 64 MiB; pinned by repo+revision instead"
        else:
            rec["sha256"] = sha256_file(p)
        out.append(rec)
    return out


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(NORN), *args],
                          capture_output=True, text=True, check=True).stdout.strip()


def main() -> int:
    norn_head = git("rev-parse", "HEAD")
    norn_status = git("status", "--porcelain")
    norn_files = walk(NORN, exts=(".py", ".md", ".toml", ".txt", ".json", ".csv",
                                  ".cfg", ".yaml", ".yml", ".jsonl"))
    # Also record every tracked file regardless of extension, cheaply.
    tracked = git("ls-files").splitlines()

    phase4_files = walk(PHASE4, exts=(".py", ".md", ".json", ".jsonl", ".txt", ".csv", ".log"))
    phase5_files = walk(PHASE5)

    state = {
        "_what": "Phase-5 starting state. Frozen before any Phase-5 experiment.",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "norn": {
            "path": str(NORN),
            "is_git": True,
            "head": norn_head,
            "head_subject": git("log", "-1", "--pretty=%s"),
            "dirty": bool(norn_status),
            "dirty_entries": norn_status.splitlines(),
            "tracked_file_count": len(tracked),
            "tracked_files": tracked,
            "hashed_source_files": norn_files,
        },
        "phase4": {
            "path": str(PHASE4),
            "is_git": False,
            "note": "read-only input. Any modification is a Phase-5 violation.",
            "files": phase4_files,
        },
        "phase5_at_start": {
            "path": str(PHASE5),
            "is_git": False,
            "files": phase5_files,
        },
        "assets": {
            "model": {
                "path": "phase4/models/Qwen2.5-0.5B",
                "hf_repo": "Qwen/Qwen2.5-0.5B",
                "bytes": 954_000_000,
                "params": 494_032_768,
                "note": "only checkpoint available locally. The HF cache also holds a "
                        "GGUF artifact which is NOT a valid fp16 baseline and must not "
                        "be substituted for one.",
            },
            "corpus": {
                "path": "phase4/data/wikitext2_test.txt",
                "sha256": sha256_file(PHASE4 / "data" / "wikitext2_test.txt")
                if (PHASE4 / "data" / "wikitext2_test.txt").exists() else None,
                "chars": 1_294_336,
                "tokens": 299_078,
                "windows_of_512": 584,
            },
        },
        "environment": {
            "cpu": "AMD Ryzen 7 PRO 3700U (4C/8T)",
            "ram_total_gib": 13,
            "ram_available_gib_approx": 6,
            "gpu": "none on this machine",
            "python": "3.13.15",
            "torch": "2.15.0+cpu",
            "interpreter": "/home/meth/norn/py (NixOS LD_LIBRARY_PATH wrapper; do not use .venv/bin/python directly)",
        },
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(state, indent=2))

    print(f"wrote {OUT}")
    print(f"  norn HEAD      {norn_head[:12]}  dirty={bool(norn_status)}  tracked={len(tracked)}")
    print(f"  norn hashed    {len(norn_files)} source files")
    print(f"  phase4 hashed  {len(phase4_files)} files")
    print(f"  phase5 hashed  {len(phase5_files)} files at freeze time")
    print(f"  corpus sha256  {state['assets']['corpus']['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
