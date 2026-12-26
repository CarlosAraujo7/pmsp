# Pré-registro da Entrada 321 (camada C da oitava revisão): a captura do KG, medida com precisão

**Motivo.** Os revisores leram na Tabela I uma queda da captura do KG com n (0.89, 0.63 e −0.22). O valor em n = 400 vem de 4.000 execuções, com meia-largura de 0.28 ponto para uma camada de 0.59. A tendência precisa de mais precisão antes de ser afirmada.

**Desenho.** O mesmo KG da Entrada 305, com o modelo verdadeiro e sementes novas (900.000.000+). São 200.000 execuções em n = 100, 60.000 em n = 200, 30.000 em n = 400 e 6.000 em n = 800, com pós-estratificação em q. S vem da Entrada 318 (em n = 800, limite inferior da Entrada 319).

**Piloto divulgado (sementes 7.000.000+, n = 100 e 200).** Testei um KG de trajetória (`pmsp/lo_tkg.py`), que faz o valor da informação expirar nos níveis em que a decisão não muda mais.
- Ele ficou de 0.003 a 0.058 ponto abaixo do KG nas quatro células: ganha em q = 0.3 e perde em q = 1. Foi abandonado antes de qualquer teste em n ≥ 400.
- O KG do piloto teve capturas de 0.38, 0.60, 0.76 e 0.24, sem pós-estratificação e com muito ruído.

**Previsões:** `results/entrada321_predictions.csv`. **Hashes:** `results/entrada321_prereg_hashes.txt`.
