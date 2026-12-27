"""analysis/eval_entrada329.py (Entrada 329). Pre-especificada: perda em niveis contra o oraculo, c = 0.4."""
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "results"
D = pd.read_csv(R / "entrada329_threshold.csv").set_index(["arm", "cell"])
B = pd.read_csv(R / "entrada324_table.csv").set_index(["arm", "cell"])
assert len(D) == 14
L, H = D.loss_levels, D.loss_hw
ev = [
    ("P329-1", f"threshold rule from n=800 to 1600: {L['tr', 'X800']:.2f} -> {L['tr', 'X1600']:.2f} levels", L["tr", "X1600"] - H["tr", "X1600"] <= L["tr", "X800"] + 1.0),
    ("P329-2", f"n=1600: threshold rule {L['tr', 'X1600']:.2f} +- {H['tr', 'X1600']:.2f}, KG {B.loss_levels['kg', 'X1600']:.2f}", L["tr", "X1600"] + H["tr", "X1600"] < B.loss_levels["kg", "X1600"] - B.loss_hw["kg", "X1600"]),
    ("P329-3", f"n=400: threshold rule {L['tr', 'X400']:.2f} behind block KG {B.loss_levels['bkg', 'X400']:.2f}", L["tr", "X400"] > B.loss_levels["bkg", "X400"]),
    ("P329-4", f"Thompson from n=400 to 1600: ratio {L['thompson', 'X1600'] / L['thompson', 'X400']:.2f} (linear would be 4)", L["thompson", "X1600"] / L["thompson", "X400"] < 2.5),
]
E = pd.DataFrame(ev, columns=["id", "observed", "held"])
E.to_csv(R / "entrada329_predictions_eval.csv", index=False)
print(D[["mean", "hw", "loss_levels", "loss_hw"]].round(3).to_string()); print(E.to_string(index=False))
