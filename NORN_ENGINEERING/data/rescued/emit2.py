import time, numpy as np, json
from pathlib import Path
from ankhdjet.frontend.hf import load_weights
from ankhdjet.backend.macro_grid import emit_layer_grid
from ankhdjet.backend.verify import verify_layer

ir, arch, scales = load_weights('SpectraSuite/TriLM_190M_Unpacked', progress=False)
out = Path('/tmp/opencode/ankh2/emit_out')
for name in ('b0_q', 'b0_gate'):
    l = next(x for x in ir.layers if x.name == name)
    W = np.asarray(l.weights['weight'].data)
    t0 = time.time()
    man = emit_layer_grid(l, out, macro_rows=64, macro_cols=32)
    dt = time.time() - t0
    print(f'{name}: {W.shape} -> {man.n_macros} macros, {man.wmat_bytes} B, {dt:.2f}s')
    # INDEPENDENT audit: reassemble from disk and compare to the checkpoint
    ok, detail = verify_layer(out / name, W)[1:]
    print(f'   bit-exact vs checkpoint: {ok}  ({detail})')
