# Pré-registro da Entrada 318 (camada B da oitava revisão): a escada de memória

**Motivo.** Dois revisores mostraram que a política (t,i) identifica q implicitamente: com q conhecido, a nossa proposição diz que o ótimo depende só do nível. Falta o degrau que só vê o nível, V(i). Um deles pediu também um cronograma livre V(t), e outro o refinamento dos 50 blocos de tempo.

**Desenho.** Cálculo exato nas cinco células, sem simulação (`experiment/run_b_ladder_entrada318.py`).
- V(t): 50 blocos, subida de gradiente com a política constante no nível, a partir da melhor troca única e de 0.5.
- V(i): um bloco, a partir do melhor limiar (varredura completa), de 0.5 e da miópica da classe.
- V(t,i): continua da política guardada (50 blocos) e refina para 100 e 200.

**Controle.** Com q conhecido, V(t,i) = V(i): é um teste de unidade (`tests/test_lo_ladder_entrada318.py`), não uma previsão.

**O que já era conhecido.**
- A Entrada 300 guarda o valor da política miópica da classe, que só vê o nível: 37.81, 62.09, 76.28, 76.58 e 76.78, abaixo do cronograma em todas as células. É um limite inferior de V(i) e informou P318-1 e P318-2.
- V(i) ótimo, V(t) livre e o refinamento não foram calculados nessas células. Os testes de unidade rodaram só com n = 20 e 30.

**Previsões:** `results/entrada318_predictions.csv`. **Hashes:** `results/entrada318_prereg_hashes.txt`.
