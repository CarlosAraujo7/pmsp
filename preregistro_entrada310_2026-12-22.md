# Pré-registro da Entrada 310 (2026-12-22): a camada do histórico se anula quando n cresce?

Camada C1 do plano da sexta revisão cega, aprovado pelo Carlos. Os quatro revisores pediram uma lei de escala da camada.

## Proposição a testar
Fixe c = T/n² e um suporte finito para q. Num tempo o(n²), as trajetórias de nível das classes se separam por Θ(n^a) níveis, enquanto a flutuação é menor. Daí:
- o par (t, i) acaba revelando q;
- uma política sem memória, que só lê o instante e o nível, imita o oráculo, e O − S → 0;
- portanto a camada do histórico, B − S ≤ O − S, também vai a zero.

## Certificado exato
A "política de faixas" (`pmsp/lo_scaling.py`):
1. joga o RLS_2 por t0 = ⌊n^a⌋ passos;
2. depois joga, em cada (bloco de t, i), a ação do oráculo da classe MAP, calculada com as distribuições progressivas exatas de cada classe sob a sua própria política.

Ela é uma política (t, i) e seu valor é exato. Logo O − valor(faixas) é um LIMITE SUPERIOR de O − S e da camada.

## Piloto exploratório (divulgado)
Verdade multiplicativa, c = 0.4, a ∈ {1.25, 1.5, 1.75}, rodado antes deste registro:

| n | 100 | 200 | 400 | 800 | 1600 |
|---|---|---|---|---|---|
| O − faixas | 2.470 | 1.910 | 1.391 | 0.963 | 0.585 |

O melhor foi sempre a = 1.25. Por isso a grade registrada passa a {1.0, 1.25, 1.5}. A célula c = 0.4 é recalculada com essa grade, mas NÃO entra nas previsões P310-1 a P310-4. Ela entra só na P310-5, que conta células.

Também no piloto, em n ≤ 200 a política de faixas fica abaixo da (t, i) da subida de gradiente (n = 100, c = 0.4: 88.26 contra 88.65). O certificado é frouxo em n pequeno.

## Previsões e hashes
- Previsões: `results/entrada310_predictions.csv`.
- Hashes: `results/entrada310_prereg_hashes.txt` (congelado em 2026-12-22T20:34:46Z).

## Execução
`experiment/run_c1_scaling_entrada310.py`: 30 trabalhos, 2 workers, prioridade BelowNormal. Todos os valores são exatos, sem simulação.
