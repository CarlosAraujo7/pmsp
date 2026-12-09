"""POST HOC (Entrada 300, 09/12/2026): o valor 'exato' do cronograma de X400 em results/entrada292b_lo_exact.csv veio de uma grade GROSSA (coarse = True: troca so' em t = 32.000) e nao e' o melhor cronograma
(85,21 contra 87,83 do cronograma validado simulado). Aqui o melhor cronograma de uma troca e' calculado exatamente numa grade fina (passo 3.200, refinada a passo 400 perto do melhor) e o cronograma validado
(troca em 12.800, da afinacao da Entrada 292) e' avaliado exatamente. Nenhuma previsao registrada da Entrada 300 usa esse valor; ele so' entra nas eficiencias descritivas.
Saida: results/entrada300_x400_schedule_fix.json. Uso: python -m analysis.posthoc_entrada300_x400_schedule"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pmsp import lo_exact as LX  # noqa: E402

n, T = 400, 64000
tabs = [LX.tables(n, (1, 2), q1=q)[0] for q in (0.3, 1.0, 3.0)]


def val(a1, a2, s):
    return float(np.mean([LX.value(n, LX.forward(n, T, P, LX.pol_switch_time(2, n, a1, a2, s))) for P in tabs]))


res = {}
for s in list(range(0, T + 1, 3200)) + [12800]:
    res[(1, 0, s)] = val(1, 0, s)
best = max(res, key=res.get)
for s in range(max(0, best[2] - 3200), best[2] + 3201, 400):
    res[(1, 0, s)] = val(1, 0, s)
best = max(res, key=res.get)
out = dict(cell="X400", best_schedule=res[best], best_switch=best[2], validated_switch=12800, validated_schedule_exact=res[(1, 0, 12800)], coarse_value_in_292b=85.21317113405878)
(ROOT / "results" / "entrada300_x400_schedule_fix.json").write_text(json.dumps(out, indent=1))
print(out)
