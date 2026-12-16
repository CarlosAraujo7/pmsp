# Pre-registro da Entrada 304 (Ciclo 67): quando o historico vale muito? Varredura de informatividade

Data: 16/12/2026. Hashes congelados em `results/entrada304_prereg_hashes.txt` ANTES de rodar. Autorizacao: o Carlos aprovou o plano da quarta revisao cega nesta ordem (16/12/2026); este e' o passo C2 de `revisao_cega_cec_2026-12-16.md`.

## Motivacao

Os quatro revisores disseram que o valor do historico ser "pequeno" (0,6 a 1,2 ponto; 18 a 30% da vantagem do oraculo sobre o cronograma) e' propriedade do desenho do laboratorio. Uma correcao: no desenho atual o operador otimo JA depende de q (com q = 0,3 o RLS_2 nunca e' melhor; com q = 1 ate' i = n/2; com q = 3 ate' i = 5n/6); o que limita a camada e' o espalhamento de q. A Entrada 303 mostrou que essa camada e' realizavel a partir de dados por planejamento (B*_fit). Aqui varremos o espalhamento para mostrar quando a camada e' grande e se o planejamento sobre o modelo ajustado continua a realiza-la.

## Desenho (`experiment/run_cycle67_lo_spread_entrada304.py`)

q em {1/s, 1, s}, equiprovaveis, multiplica a P(melhora) do RLS_2; s em {1,5; 3; 10; 30}; n = 100; T em {1000, 2500, 4000} (c = 0,10; 0,25; 0,40): 12 celulas. Por celula: cronograma exato de uma troca (201 instantes), a melhor (t, i) em 50 blocos (subida de gradiente exata, dois pontos iniciais), o B* (DP exata, G = 30) e o oraculo; Thompson e Bayes-miope com o modelo verdadeiro (20.000 repeticoes pareadas, semente 5.000.000+); o B*_fit3 planejado sobre o modelo ajustado de 500 execucoes de afinacao (semente 300.000.000+), como na Entrada 303.

## Proposicao (para o texto; checada numericamente)

Com (t, i)* a melhor politica de tempo e nivel, B* a de Bayes e O o oraculo: (t, i)* <= B* <= O; e se uma mesma politica (t, i) e' otima para todo q do suporte, entao (t, i)* = B* = O, isto e', a camada do historico e o valor da informacao perfeita alem do estado sao nulos. (Prova: a politica comum e' admissivel em cada degrau e atinge o oraculo.) O caso s = 1 e a ordem da escada sao testados em `tests/test_lo_spread_entrada304.py`.

## Piloto (sementes 6.000.000+, 4.000 repeticoes, so' T = 2500, sem a (t, i))

| s | cronograma | B* | oraculo | Thompson | miope |
|---|---|---|---|---|---|
| 1,5 | 66,21 | 66,78 | 67,24 | 66,42 | 66,49 |
| 3 | 67,59 | 70,55 | 71,77 | 69,51 | 69,68 |
| 10 | 67,33 | 71,19 | 72,47 | 70,59 | 68,79 |
| 30 | 67,31 | 71,26 | 72,47 | 70,81 | 67,99 |

O piloto informou as previsoes; a (t, i), as outras duas orcamentos e o B*_fit3 nao foram pilotados.

## Previsoes (6; `results/entrada304_predictions.csv`)

| id | previsao | regra |
|---|---|---|
| P304-1 | H = B* - (t, i) cresce com s | estritamente crescente em >= 2 de 3 orcamentos |
| P304-2 | com s = 1,5, H fica abaixo da margem | H < 0,5 nos 3 |
| P304-3 | com s = 30, H >= 1 ponto | em >= 2 de 3 |
| P304-4 | o Bayes-miope fica mais para tras com s grande (aprendizado incompleto) | miope - (t, i) menor em s = 30 que em s = 3 nos 3 |
| P304-5 | o planejamento sobre o modelo ajustado realiza a maior parte de H | captura >= 0,5 em >= 2/3 das celulas com H >= 0,5 |
| P304-6 | o planejamento sobre o modelo ajustado e' >= Thompson com o modelo verdadeiro | em >= 2/3 das celulas com H >= 0,5 |

## Limites conhecidos

- O efeito de q continua multiplicativo e so' no RLS_2; um segundo tipo de informatividade (q nos dois operadores, terceiro operador) fica fora (a DP exata so' tem a crenca de 3 atomos e supoe que o RLS_1 nao informa).
- n = 100 apenas (a Entrada 303 mostrou que a grade G = 30 perde 0,43 em n = 400).
