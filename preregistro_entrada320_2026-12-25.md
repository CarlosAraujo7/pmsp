# Pré-registro da Entrada 320 (camada D1 da oitava revisão): comparadores que não conhecem a função

**Motivo.** Os quatro revisores notaram que, em D = 20, a estratégia e o cronograma validados conhecem a função e os aprendizes não.

**Desenho.** Reanálise das Entradas 313, 314 e 316, sem execuções novas (`analysis/eval_entrada320.py`, congelado).
- Estratégia e cronograma agregados, escolhidos na afinação das 24 funções juntas, e também deixando de fora a função avaliada.
- 27 aprendizes e a escolha aleatória, avaliados no teste, pareados pela execução.

**O que já era conhecido.** As médias dos aprendizes contra a estratégia por função (melhor −0.375, aleatória −0.32). Os comparadores agregados em D = 20 não foram calculados. O teste de fumaça usou números aleatórios.

**Previsões:** `results/entrada320_predictions.csv`. **Hashes:** `results/entrada320_prereg_hashes.txt`.
