# Pre-registro da Entrada 303 (Ciclo 66): a perda do aprendiz online e' da prior ou de aprender online?

Data: 16/12/2026. Hashes congelados em `results/entrada303_prereg_hashes.txt` ANTES de rodar. Autorizacao: o Carlos aprovou o plano da quarta revisao cega nesta ordem (16/12/2026: "Sim, pode seguir com o plano nessa ordem"); este e' o passo C1 (e o B1) de `revisao_cega_cec_2026-12-16.md`.

## Motivacao

Os quatro revisores da quarta revisao cega notaram que a frase do v11 "a perda esta em aprender online, nao nos dados" nao e' identificada: o aprendiz online com tabelas aprendidas (`ratio_ts`, Entrada 300) usa uma prior PLANA sobre o fator (41 pontos em [0,1; 10]) e tabelas medias sobre q, enquanto a politica offline (t, i) por dados (Entrada 302) usa o modelo ajustado (tabela do RLS_1, f(i) e uma prior empirica de 5 atomos). A conferencia no codigo confirmou. Aqui os aprendizes online recebem o MESMO modelo ajustado, das MESMAS execucoes de afinacao.

## Desenho (`pmsp/lo_matched.py`, `experiment/run_cycle66_lo_matched_entrada303.py`)

Nas cinco celulas da Entrada 300 (X10, X25, X40, XN200, X400), com as execucoes de afinacao da Entrada 302 (sementes 300.000.000+, 500 execucoes; 200 em X400) e a mesma estimacao (`pmsp/lo_plugin.py`):

- online com o modelo ajustado: Thompson (`lo_ctx.sim_ctx`, agent 3, com os atomos e as tabelas ajustadas no lugar da grade plana e das tabelas medias) e Bayes-miope (`lo_matched.sim_myopic_model`), cada um com a prior de 5 atomos (a da Entrada 302) e de 3 atomos (tercis);
- B*_fit: a politica de Bayes otima sob o modelo ajustado de 3 atomos (a DP do B* da Entrada 300, grade do simplex G = 30), guardada em bits e simulada sob o modelo verdadeiro com a crenca exata do modelo ajustado (acao do ponto mais proximo da grade);
- controles nas mesmas repeticoes pareadas (semente 5.000.000+, o numero de repeticoes da Entrada 300): `ratio_ts` (deve reproduzir a Entrada 300 repeticao a repeticao), Thompson e Bayes-miope com o modelo verdadeiro e o B* verdadeiro simulado pela mesma rotina (validacao contra o B* exato);
- B1: a (t, i) do modelo verdadeiro da Entrada 300 (50 blocos) refinada para 100 e 200 blocos (250 em X25, para alinhar os blocos com T), partindo da politica gravada; valor exato.

## Decisao de desenho tomada ANTES da bateria (registrada)

A primeira versao de `lo_matched.py` avaliava o B*_fit por uma DP cruzada com interpolacao (valores V_k por q verdadeiro carregados na mesma passagem). O teste de validacao mostrou, em n = 30, T = 400, um vies de interpolacao de 1,35 ponto (G = 12) e 0,45 ponto (G = 30), que cai lentamente com G (0,16 em G = 60): maior que os efeitos medidos. A avaliacao foi trocada pela simulacao da politica em bits antes de qualquer bateria.

## Piloto (sementes separadas, nao usadas na bateria: afinacao 399.000.000+, teste 6.000.000+, 4.000 repeticoes)

| celula | ratio_ts | ts_fit5 | my_fit5 | ts_true | B*_fit3 (sim) | B* sim | B* exato |
|---|---|---|---|---|---|---|---|
| X10 | 39,17 | 38,21 | 38,78 | 39,51 | 39,41 | 40,34 | 40,37 |
| X25 | 68,14 | 69,02 | 69,19 | 69,57 | 70,09 | 70,37 | 70,51 |

O piloto informou as previsoes (X10 e X25); X40, XN200 e X400 nao foram pilotados.

## Previsoes (5; `results/entrada303_predictions.csv`)

| id | previsao | regra |
|---|---|---|
| P303-1 | com o mesmo modelo ajustado, o Thompson online ganha >= 0,5 ponto sobre o `ratio_ts` (prior plana) | em >= 3 de 5 |
| P303-2 | com o mesmo modelo ajustado, o Thompson online fica a ate' 0,5 ponto (ou acima) da (t, i) por dados | em >= 3 de 5 |
| P303-3 | o B*_fit (3 atomos) supera a (t, i) por dados em >= 0,3 ponto: o valor do historico sobrevive ao ajuste | em >= 3 de 5 |
| P303-4 | o B*_fit perde no maximo 0,8 ponto para o B* exato do modelo verdadeiro | em >= 4 de 5 |
| P303-5 | refinar a (t, i) do modelo verdadeiro para 100 e 200 (250) blocos sobe o valor em menos de 0,15 ponto | nas 10 |

## Regra de leitura (registrada)

- Parcela da perda do aprendiz online atribuivel a prior/modelo: (ts_fit5 - ratio_ts) / ((t, i) por dados - ratio_ts), nas celulas em que o denominador e' >= 0,5.
- Se ts_fit5 ou my_fit5 ficar >= (t, i) por dados - 0,3 em >= 3 de 5 celulas, o texto dira que, com o mesmo modelo, aprender online nao perde para a politica offline e que a perda do v11 era da prior/modelo; caso contrario dira que aprender online com o modelo ajustado ainda perde, e quanto.
- O B*_fit e' um limite do que o historico vale com o modelo ajustado; nao e' um aprendiz da literatura.

## Limites conhecidos

- A forma multiplicativa do efeito de q e' suposta, como no `ratio_ts` e na Entrada 302.
- O B*_fit usa 3 atomos (a DP so' tem a grade de 3 atomos); a (t, i) por dados usa 5. Os aprendizes online sao rodados com 5 e com 3 para separar o numero de atomos.
- A simulacao do B* arredonda a crenca para a grade (G = 30); a validacao com o modelo verdadeiro mede esse efeito.
