# Pré-registro da Entrada 314: aprendizes online do DE em D = 20 contra o cronograma validado

O Carlos aprovou ("pode seguir com o recomendado").

**Pergunta.** Na Entrada 313, um cronograma de três segmentos validado na afinação ganha 0.63 década da estratégia fixa validada. Algum seletor online chega a esse degrau, ou o ultrapassa?

**Desenho.** `experiment/run_de20_learners_entrada314.py`.
- Métodos: os 7 seletores do hospedeiro congelado, com hiperparâmetros padrão (ql_std, ql_rt, ucb, pg, pm, ap, etc), mais a escolha aleatória.
- Mesmas 720 execuções da Entrada 313, com as mesmas sementes e a mesma população inicial. O pareamento é testado em `tests/test_de20_pairing_entrada314.py`.
- O aprendiz validado VL é o melhor por função na afinação.

**Análise pré-especificada.** Em `analysis/eval_entrada314.py`, congelado. Foi testado com dados sintéticos.

**Piloto.** Só medi o tempo (sementes 7.700.000 em f5 e f21); não olhei os resultados.

**Previsões:** `results/entrada314_predictions.csv`.

**Hashes:** `results/entrada314_prereg_hashes.txt`.
