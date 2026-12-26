# Pré-registro da Entrada 322 (camada D2 da oitava revisão): controle positivo dos aprendizes do DE

**Motivo.** Os 27 aprendizes ficam abaixo da escolha aleatória em D = 20. Três revisores pediram um caso em que eles possam vencer.

**Desenho.** `pmsp/de_planted.py`: cinco cópias da mesma estratégia (rand/1/bin). Uma cópia oculta por execução funciona sempre; as outras perdem a geração com probabilidade δ, de 0.9 (forte) ou 0.5 (fraca).
- São 24 funções, instâncias 6 a 10 e 2 sementes novas, com 7 aprendizes e 3 créditos.
- O competidor sem informação é o melhor entre a cópia fixa e a escolha uniforme, escolhido a favor dele. O oráculo joga sempre a cópia boa.

**Alcance.** O controle testa os 7 aprendizes do hospedeiro, não os dois por segmento da Entrada 316. O efeito plantado é uma diferença de velocidade constante no tempo; não testa a aprendizagem de um cronograma.

**O que já foi visto.** Dois testes de unidade (D = 5) e a medição de tempo; nenhum desempenho dos aprendizes em D = 20 foi olhado.

**Previsões:** `results/entrada322_predictions.csv`. **Hashes:** `results/entrada322_prereg_hashes.txt`.
