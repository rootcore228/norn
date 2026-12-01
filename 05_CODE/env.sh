# Norn environment setup (NixOS: pip wheels need Nix store libraries on the loader path).
#
# Why this file exists: NixOS has no /usr/lib, so the manylinux numpy/scipy wheels
# cannot find libz/libstdc++/libgfortran/libopenblas.  Rather than patchelf the
# wheels (fragile, breaks on every reinstall) we point the dynamic loader at the
# store paths.  This is environment plumbing, not part of the simulator.
#
# Usage:  source env.sh   &&   python ...
#     or: source env.sh   &&   .venv/bin/python -m pytest -q

export NORN_ROOT="${NORN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)}"
export LD_LIBRARY_PATH="/nix/store/lw86vj9kfwgvlivg3p8qg2nibpmhmsl9-zlib-1.3.2/lib:/nix/store/picd7882fdf3djp9k3jzfmldp10xp01x-gfortran-15.3.0-lib/lib:/nix/store/nlg0vijaii4b4h8y5z407fsadf8z36ds-openblas-0.3.33/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$NORN_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

#: Convenience alias; agents must use this interpreter.
norn_py() { "$NORN_ROOT/.venv/bin/python" "$@"; }
export -f norn_py 2>/dev/null || true
