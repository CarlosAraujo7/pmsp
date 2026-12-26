"""analysis/eval_entrada319.py (Entrada 319): a distancia O - S em niveis cresce como log n ou como raiz de n?"""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1] / "results"
D = pd.read_csv(R / "entrada319_rate.csv")
G = D.groupby(["c", "n"]).gap_levels.min().unstack("n")
inc = G.diff(axis=1)
late = np.log(G[3200] / G[800]) / np.log(4)
ev = [
    ("P319-1", f"gap at n=1600, c=0.4: {G.loc[0.4, 1600]:.2f} levels", bool(G.loc[0.4, 1600] <= 8.0)),
    ("P319-2", f"local power of the gap in n, 800 to 3200: {late.round(3).to_dict()}", bool((late < 0.35).all())),
    ("P319-3", f"last increment per doubling at c=0.4: {inc.loc[0.4, 3200]:.2f} vs mean of the earlier ones {inc.loc[0.4, [200, 400, 800]].mean():.2f}", bool(inc.loc[0.4, 3200] <= 1.5 * inc.loc[0.4, [200, 400, 800]].mean())),
]
E = pd.DataFrame(ev, columns=["id", "observed", "held"])
E.to_csv(R / "entrada319_predictions_eval.csv", index=False)
G.to_csv(R / "entrada319_table.csv")
pd.set_option("display.width", 200)
print(G.round(2).to_string()); print(inc.round(2).to_string()); print((G / G.columns.to_numpy() * 100).round(3).to_string()); print(E.to_string(index=False))
