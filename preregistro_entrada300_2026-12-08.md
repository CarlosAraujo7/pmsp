# Pre-registro da Entrada 300 (Ciclo 63): laboratorio 2, a escada de informacao

Data: 08/12/2026. Escrito e com hashes congelados (`results/entrada300_prereg_hashes.txt`) ANTES de rodar qualquer parte da bateria. Autorizacao: o Carlos aprovou o recentramento e as trilhas 1 a 3 ("Certo, pode prosseguir de acordo com a ordem recomendada", 08/12/2026).

## Motivacao

A terceira revisao cega (03/12/2026) e a analise exploratoria da Entrada 299 mostraram que, no laboratorio com qualidade oculta, a melhor politica offline que usa o instante e o nivel (t, i) iguala os aprendizes em n = 100 e 200, e que o otimo bayesiano exato B* fica ~1 ponto acima dela. Faltava: (a) n = 400, onde o Thompson ganha +2,5 pontos do cronograma e a (t, i) completa nao coube; (b) aprendizes que NAO recebem a estrutura do processo; (c) eficiencia contra B* como estimando registrado.

## Escada de informacao (degraus, todos com o mesmo espaco de acoes)

1. tempo: cronograma de tempo validado (exato, Entradas 292/295);
2. estado: melhor politica offline (t, i) em 50 blocos de tempo (`pmsp/lo_ti.py`; gradiente exato, dois pontos iniciais; limite inferior da melhor (t, i) em blocos e limite superior do que uma afinacao por dados alcancaria, porque usa o modelo e a prior);
3. historia: otimo bayesiano B* (`pmsp/lo_bamdp.py`, G = 30; erro da grade ~0,1 ponto, medido na Entrada 299);
4. q conhecido: oraculo informado (exato).

Aprendizes (simulados, pareados repeticao a repeticao com as Entradas 292/295): Bayes miope e Thompson com a estrutura verdadeira (Entrada 295, ja' gravados), e tres novos (`pmsp/lo_ctx.py`): `ctx_ts` (Thompson contextual generico, Beta(1,1) por operador e faixa de nivel, 10 faixas), `ctx_eb` (o mesmo com previa aprendida offline por Bayes empirico, forca s em {2, 20, 200} escolhida na validacao), `ratio_ts` (Thompson com tabelas aprendidas offline e fator multiplicativo desconhecido numa grade de 41 pontos).

Celulas: X10, X25, X40 (n = 100), XN200 (n = 200), X400 (n = 400). Sementes: teste 5.000.000+ (as mesmas das Entradas 292/295), afinacao 300.000.000+, validacao 301.000.000+.

## Previsoes (12 verificacoes; `results/entrada300_predictions.csv`)

| id | previsao | regra |
|---|---|---|
| P300-1a..d | a (t, i) em 50 blocos perde pouco contra a (t, i) por instante do piloto | ti >= piloto - 0,10 em X10, X25, X40, XN200 |
| P300-2 | em n = 400 a melhor politica offline de estado ainda iguala o Thompson | abs(ti - Thompson) <= 0,5 em X400 |
| P300-3 | em n = 400 a camada so' de aprendizado em execucao fica >= 0,5 ponto | B* - ti >= 0,5 em X400 |
| P300-4 | o `ctx_ts` generico fica abaixo do cronograma validado | diferenca pareada < 0 em >= 4 de 5 celulas |
| P300-5 | o `ctx_eb` fica > 0,5 ponto abaixo do Thompson com a estrutura verdadeira | nas 5 celulas |
| P300-6 | o `ratio_ts` (tabelas aprendidas) fica a ate' 0,5 ponto do Thompson com as tabelas verdadeiras | em >= 4 de 5 celulas |
| P300-7 | nenhum aprendiz passa a melhor (t, i) por mais de 0,5 ponto | em nenhuma celula |
| P300-8 | o melhor aprendiz captura menos da metade da camada so' de aprendizado em execucao (B* - ti) | nas 5 celulas |
| P300-9 | a previa offline ajuda o aprendiz generico (`ctx_eb` >= `ctx_ts`, pareado) | em >= 4 de 5 celulas |

Nao sao previsoes (ja' conhecidas pela Entrada 299 e relatadas so' descritivamente): os valores de B* em X10, X25, X40, XN200 e X400, e o custo de informacao (oraculo menos B*).

## Estimandos descritivos

Eficiencia contra B*: (L - cronograma) / (B* - cronograma). Captura da camada so' de aprendizado em execucao: (L - ti) / (B* - ti). Margem de equivalencia do laboratorio: 0,5 ponto (a mesma das entradas anteriores).

## Riscos conhecidos

- A subida de gradiente nao garante o otimo global da (t, i); o valor relatado e' um limite inferior (dois pontos iniciais).
- Em X400 o aprendiz Thompson foi simulado com 4.000 repeticoes (meia largura de 90% ~0,28 ponto); as comparacoes com degraus exatos usam a media simulada.
- O cronograma validado simulado (`sched_val`) difere do cronograma exato por ruido de amostragem (~0,1 ponto); as comparacoes pareadas usam o simulado, as comparacoes com degraus exatos usam o exato.
