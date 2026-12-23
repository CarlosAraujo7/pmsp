# Pré-registro da Entrada 315 (camada B1 da sétima revisão): o estado acrescenta algo além do tempo no DE em D = 20?

**Contexto.** Os revisores pediram que se medisse se há variação natural dentro da execução num hospedeiro prático, em vez de injetá-la.

**Desenho.** Reanálise das bifurcações da Entrada 313, sem execuções novas: `analysis/eval_entrada315.py`, congelado.
- Um degrau offline com realimentação de estado escolhe a segunda e a terceira estratégias por limiares no erro observado nos cortes.
- As regras são ajustadas nas execuções de afinação e avaliadas no teste, contra o cronograma validado.
- Mede-se também o limite de retrospecto da escolha do terceiro segmento por execução, descontado o nulo de ruído.

**Nada foi calculado antes deste registro.**

**Previsões:** `results/entrada315_predictions.csv`. **Hashes:** `results/entrada315_prereg_hashes.txt`.
