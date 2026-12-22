# Pré-registro da Entrada 311: a camada do histórico com qualidade oculta que deriva

Camada C2 do plano da sexta revisão cega (aprovado pelo Carlos), redesenhada depois da Entrada 310. O Carlos pediu para continuar de onde paramos, depois que propus este redesenho.

**Hipótese.** Na Entrada 310 a camada some quando n cresce, porque o nível acumulado revela uma qualidade FIXA. Se q troca durante a execução (cadeia de Markov com λ trocas esperadas por execução, λ fixo quando n cresce), o nível acumulado não revela o valor ATUAL:
- o Bayes-ótimo detecta cada troca pela história recente, em tempo o(n²), e se aproxima do oráculo;
- a política (t, i) não detecta as trocas;
- logo a camada B − S não deve encolher com n.

**Método.** `pmsp/lo_drift.py` (oráculo, (t, i) e Bayes-ótimo exatos sobre a conjunta (z, i); núcleos compilados com numba) e `experiment/run_c2_drift_entrada311.py`.
- Verdade multiplicativa, c = 0.4, n ∈ {100, 200, 400}, λ ∈ {0, 2, 8}.
- λ = 0 é o controle estático, calculado com o mesmo código. Deve reproduzir B e S das Entradas 305/306 (89.633/88.647, 90.584/89.757, 91.184/90.589), com tolerância de 0.01 para o S da subida.

**Testes:** `tests/test_lo_drift_entrada311.py` (5 testes):
- limite estático exato;
- gradiente contra diferenças finitas;
- valor exato contra simulação;
- ordem da escada;
- versão numba contra a versão Python.

**Piloto, divulgado.** Rodei só n = 100, sem sementes (tudo exato):

| λ | B − S | O − S |
|---|---|---|
| 0 | 0.989 | 2.087 |
| 2 | 2.223 | 4.490 |
| 8 | 1.504 | 3.571 |

Antes deste registro não vi nada com n = 200 ou n = 400.

**Previsões:** `results/entrada311_predictions.csv`.

**Hashes:** `results/entrada311_prereg_hashes.txt`.

**Execução:** 9 trabalhos, 2 workers, prioridade BelowNormal.
