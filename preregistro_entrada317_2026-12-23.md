# Pré-registro da Entrada 317 (camada C2 da sétima revisão): uma política bayesiana sobre um modelo ajustado acrescenta algo no DE em D = 20?

**Contexto.** No laboratório (Entrada 308), o KG sobre um modelo EM sem forma fixa ficou acima da sua própria política (t,i) planejada. Os revisores pediram o análogo num hospedeiro prático.

**Desenho.** Reanálise das bifurcações da Entrada 313, sem execuções novas: `analysis/eval_entrada317.py`, congelado.
- Por função, ajusta-se nas 10 execuções de afinação uma mistura de K classes latentes sobre os 155 valores da árvore (médias por classe e variâncias por profundidade). O ajuste usa EM com 20 partidas e sementes fixas.
- A política escolhe as três estratégias de forma Bayes-ótima sob o modelo ajustado, por Monte Carlo com 400 sorteios fixos.
- K=1 é o controle sem informação da execução e deve reproduzir o cronograma. K=2 é o degrau com informação.
- A avaliação é no teste (20 execuções), contra o cronograma validado.

**Teste de fumaça (só em dados sintéticos, antes do registro).**
- Três funções aleatórias e um controle positivo, em que a classe aparece no primeiro corte e muda a melhor terceira estratégia.
- No controle positivo, K=2 ganhou +1.01 (meia-largura 0.41). K=1 reproduziu o cronograma em 4 de 4.

**Nada foi calculado nos dados reais antes deste registro.** Previsão a priori: a Entrada 315 já limita a informação do último corte, então espero ganho nulo.

**Previsões:** `results/entrada317_predictions.csv`. **Hashes:** `results/entrada317_prereg_hashes.txt`.
