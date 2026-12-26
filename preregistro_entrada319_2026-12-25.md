# Pré-registro da Entrada 319 (camada C da oitava revisão): lei logarítmica para O − S

**Conjectura e argumento.** Com T = c·n², O − S = O(log n) níveis.
- Uma sonda de C·n·ln n passos do RLS_2 custa O(log n) níveis. O déficit não cresce em média, porque a taxa do oráculo não aumenta com o nível.
- Depois dela, a separação entre os níveis de cada q cresce como t/n, e a chance de erro no passo t é e^(−κt/n). A soma sobre t é O(n^(1−κC)).

**Cálculo.** Exato, política de faixas (limite superior de O − S), com o menor valor entre C = 1, 2 e 4, para n = 100 a 3200.

**Piloto divulgado (c = 0.4, n ≤ 400).** Com C = 2 e 200 blocos: 3.05, 3.91 e 4.80 níveis. Os tamanhos n ≥ 800 não foram calculados com esta sonda. A Entrada 310, com sondas n^a, já tinha valores até 1600.

**Previsões:** `results/entrada319_predictions.csv`. **Hashes:** `results/entrada319_prereg_hashes.txt`.
