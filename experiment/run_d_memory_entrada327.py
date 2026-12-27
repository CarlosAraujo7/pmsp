"""experiment/run_d_memory_entrada327.py (Entrada 327): 8 funcoes (as de maior ganho em retrospecto na Entrada 313 com o primeiro terco na estrategia 0), 300 instancias novas (101-400), 1 execucao cada. 1 processo, retomavel."""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pmsp import de_memory as M  # noqa: E402

FUNS, INSTS, CH = (7, 6, 12, 2, 13, 10, 11, 14), range(101, 401), 50
R = ROOT / "results"

if __name__ == "__main__":
    t0 = time.time()
    for c in range(0, len(INSTS), CH):
        for fun in FUNS:
            out = R / f"entrada327_f{fun:02d}_{c // CH}.npz"
            if out.exists():
                continue
            rows = [M.fork_run(fun, i, 327_000_000 + 1000 * fun + i) for i in INSTS[c:c + CH]]
            np.savez_compressed(out, **{k: np.stack([r[j] for r in rows]).astype(np.float32) for j, k in enumerate(("s1", "h1", "s2", "h2", "cost"))}, inst=np.array(INSTS[c:c + CH]))
            M.DH._CACHE.clear()
            print(out.name, round(time.time() - t0), "s", flush=True)
