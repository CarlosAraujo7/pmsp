# Registros da quinta revisao cega do artigo do CEC (2026-12-21)

Material: cec/cec2027_v12_anon.pdf (md5 000b4a4d4d8c0d1d28e903429d8d0926), pasta isolada C:\cec_review_r5, quatro revisores de contexto limpo (opus), lentes das rodadas 2-4. Instrucoes em INSTRUCOES_dos_revisores.md. Sintese e plano em ../revisao_cega_cec_2026-12-21.md.

O revisor 4 tem um registro condensado em arquivo proprio. Os textos integrais dos quatro estao na transcricao da sessao; abaixo ficam as linhas de nota (literais) e o resumo das criticas de 1-3.

Revisor 1 (EC e hiper-heuristicas):
SCORES: content_novelty=60; overall=54; relevance=5; originality=3; soundness=3; evaluation=3; significance=3; clarity=2; ceiling=71; recommendation=borderline; confidence=4
Pontos: circularidade (aprendizes com o modelo verdadeiro); laboratorio estreito; limite do DE otimista e de uma troca; unidades = funcoes, medias puxadas por poucas; falta DE-DDQN no DE; razoes de eficiencia instaveis; "registered" -> "pre-specified"; rotulo oculto = selecao por execucao. Propostas: limite sem vies, estimador da camada do historico em hospedeiros praticos, KG com abstencao no rotulo oculto, teorema da camada zero, escala com n, limite KG vs B*, segundo laboratorio, DE-DDQN.

Revisor 2 (metodologia e estatistica):
SCORES: content_novelty=57; overall=52; relevance=4; originality=3; soundness=3; evaluation=3; significance=3; clarity=2; ceiling=68; recommendation=weak reject; confidence=4
Pontos: degrau (t,i) e limite inferior; o nivel i ja carrega informacao sobre q; aprendizes estruturados sao planejadores; modelo ajustado bem especificado; laboratorio pequeno, falha em n=400; limite do DE otimista; margens sem justificativa, familia de Holm indefinida, Fisher sem poder, SHADE inconclusivo; previsoes sem contagem no texto; custo de CPU nao medido. Propostas: (t,i) exato por iteracao de politica, KG robusto a ma especificacao, limite sem vies, identidade de decomposicao com "se e somente se", crescimento com o espalhamento, suboptimalidade do miope / quase otimalidade do KG, laboratorio maior, hospedeiro com variavel oculta real, DAC por RL profundo.

Revisor 3 (escalonamento e PO):
SCORES: content_novelty=60; overall=52; relevance=4; originality=3; soundness=3; evaluation=3; significance=3; clarity=2; ceiling=71; recommendation=weak reject; confidence=4
Pontos: (t,i) limite inferior (politica sem memoria num POMDP); camada pequena e dependente da parametrizacao; KG esperado; limite do DE otimista, piso em 13 funcoes; potencial pratico nao preve; D=10 so; falta DAC por RL profundo, L-SHADE, jSO. Propostas: limite sem vies, diagnostico do historico por modelo ajustado, KG nos hospedeiros praticos, Shapley das camadas, limite por informacao mutua condicional, KG = parada otima com um braco informativo, epsilon-suficiencia do estado, (t,i) exato por programa inteiro, laboratorio mais rico, ma especificacao, hospedeiro com variavel plantada. (Leu o -0.22 de n=400 como do IDS; no artigo e do KG.)
