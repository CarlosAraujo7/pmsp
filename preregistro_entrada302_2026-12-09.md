# Pre-registro da Entrada 302 (Ciclo 65): a politica offline de estado afinada por dados

Data: 09/12/2026. Hashes congelados em `results/entrada302_prereg_hashes.txt` ANTES de rodar. Autorizacao: o Carlos pediu para prosseguir com os proximos passos (09/12/2026); este e' o passo 2 da lista.

## Motivacao

Na Entrada 300 a melhor politica offline (t, i) usava o modelo verdadeiro (tabelas e prior de q), um limite superior do que uma afinacao offline alcancaria. A pergunta: com os MESMOS dados de afinacao que o aprendiz online com tabelas aprendidas (`ratio_ts`) usou, uma politica offline com realimentacao de estado construida so' dos dados ainda iguala ou supera os aprendizes?

## Desenho (`pmsp/lo_plugin.py`, `experiment/run_cycle65_lo_plugin_entrada302.py`)

As execucoes de afinacao da Entrada 300 (operador sorteado a cada decisao; sementes 300.000.000+; 500 execucoes, 200 em X400) dao: a tabela do RLS_1 por nivel; para o RLS_2, o modelo P2_r(i) = min(1, q_r f(i)) com f e os q_r por execucao por maxima verossimilhanca alternada (grade de 81 pontos em [0,05; 20]); uma prior empirica de 5 atomos de pesos iguais (pontos medios dos quintis de log q_r), sem usar o numero nem os valores verdadeiros de q. A politica (t, i) em 50 blocos e' otimizada sob o modelo estimado (dois pontos iniciais; a escolha entre eles usa so' o modelo estimado) e avaliada EXATAMENTE sob o modelo verdadeiro. Um piloto com sementes separadas (399.000.000+, nao usadas na bateria) mostrou que a estimacao recupera atomos perto de 0,3, 1 e 3 e a tabela do RLS_1 com erro <= 0,002.

## Previsoes (4; `results/entrada302_predictions.csv`)

| id | previsao | regra |
|---|---|---|
| P302-1 | com os mesmos dados, a politica offline de estado supera o aprendiz online com tabelas aprendidas | em >= 4 de 5 celulas |
| P302-2 | a (t, i) por dados perde no maximo 0,5 ponto para a (t, i) do modelo verdadeiro | em >= 4 de 5 |
| P302-3 | a (t, i) por dados supera o cronograma exato em pelo menos 0,5 ponto | em >= 4 de 5 |
| P302-4 | a (t, i) por dados fica a ate' 0,5 ponto (ou acima) do Thompson com as tabelas VERDADEIRAS | em >= 4 de 5 |

## Limites conhecidos

- A forma multiplicativa do efeito de q (q multiplica a P(melhora) do RLS_2) e' suposta, como no `ratio_ts`; a comparacao e' justa entre os dois, nao contra um analista que nao saiba a forma.
- A avaliacao e' exata (sem ruido); as comparacoes com os aprendizes usam as medias simuladas da Entrada 300 (meia largura de 90% de 0,1 a 0,3).
