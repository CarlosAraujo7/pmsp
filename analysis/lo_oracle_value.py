"""Valor do oraculo por celula, como na Entrada 324 (results/entrada324_table.csv, coluna O)."""
from pathlib import Path

import pandas as pd


def oracle(cell):
    return float(pd.read_csv(Path(__file__).resolve().parents[1] / "results" / "entrada324_table.csv").groupby("cell").O.first()[cell])
