# Pre-registro da Entrada 305 (Ciclo 68): aprendizes conscientes do horizonte (knowledge gradient e IDS)

Data: 21/12/2026. Hashes congelados em `results/entrada305_prereg_hashes.txt` ANTES da bateria. Autorizacao: o Carlos aprovou o plano da quarta revisao cega (16/12/2026: "Sim, pode seguir com o plano nessa ordem") e, em 21/12/2026, pediu para prosseguir "em execucao de resultados e pesquisas paralelas com foco pesado", com no maximo dois workers. Este e' o passo C3 de `revisao_cega_cec_2026-12-16.md`, que o plano reservava para a edicao especial; foi adiantado porque e' barato (so' simulacao) e porque o piloto contradiz uma frase do rascunho v12.

## Motivacao

O revisor R4 da quarta revisao pediu aprendizes mais fortes que Thompson e o Bayes-miope: o knowledge gradient (Ryzhov, Powell e Frazier 2012) e o information-directed sampling (Russo e Van Roy 2014/2018). O v12 afirma que "nenhum aprendiz heuristico captura mais de um quarto" da camada do historico e que os aprendizes online com o modelo ajustado igualam a (t, i) por dados. O piloto abaixo sugere que o KG captura uma parte maior e supera a (t, i) por dados; se a bateria confirmar, essas duas frases mudam.

## Desenho

`pmsp/lo_horizon.py` (KG online, IDS aleatorizado sobre a acao otima no nivel atual, Bayes-miope de validacao; descricao completa no cabecalho) e `experiment/run_cycle68_lo_horizon_entrada305.py`:
- main: as cinco celulas da Entrada 300 (X10, X25, X40, XN200, X400; q em {0,3; 1; 3}); o mesmo numero de repeticoes pareadas de teste da Entrada 300 (semente 5.000.000+); modelos 'true', 'fit3' e 'fit5' (o mesmo modelo ajustado das Entradas 302/303, mesmas execucoes de afinacao). Validacao: o Bayes-miope deve reproduzir my_true, my_fit3 e my_fit5 da Entrada 303 repeticao a repeticao.
- spread: as doze celulas da Entrada 304 (n = 100, T em {1000, 2500, 4000}, q em {1/s, 1, s}); 20.000 repeticoes; modelos 'true' e 'fit3' (as mesmas 500 execucoes de afinacao da Entrada 304). Validacao: o Bayes-miope verdadeiro reproduz o 'myopic' da Entrada 304.
- Analise: `analysis/report_entrada305_horizon.py`; capturas contra os degraus EXATOS (t, i) e B* das Entradas 300 e 304; meias larguras de 90%; diferencas entre metodos simulados pareadas.
- A bateria so' roda depois que a Entrada 304 terminar (ela le os arquivos da 304) e com 2 workers.

## Piloto (sementes 7.000.000+, disjuntas das de teste; 4.000 repeticoes; so' n = 100)

Modelo verdadeiro, celulas principais (degraus exatos da Entrada 300 entre parenteses):

| celula | miope | Thompson | KG | IDS | ((t, i); B*) |
|---|---|---|---|---|---|
| X10 | 39,34 | 39,10 | 39,96 | 39,72 | (39,76; 40,37) |
| X25 | 69,04 | 68,99 | 69,92 | 69,60 | (69,33; 70,51) |
| X40 | 88,57 | 88,39 | 89,26 | 89,01 | (88,65; 89,63) |

Modelo ajustado (afinacao real, sementes 300.000.000+; teste com as sementes do piloto): KG - miope = +0,39 / +0,61 / +0,51 (3 atomos) e +0,51 / +0,77 / +0,55 (5 atomos); KG_fit3 = 39,24 / 69,75 / 89,21, contra a (t, i) por dados 39,01 / 68,94 / 88,38 (exata, Entrada 302) e o B*_fit3 39,65 / 70,25 / 89,49 (Entrada 303, sementes de teste).

Varredura (verdadeiro): KG - miope = 0,00 / 0,47 / 1,59 / 2,28 (T = 1000, s = 1,5 / 3 / 10 / 30), -0,01 / 0,69 / 2,12 / 2,99 (T = 2500), 0,01 / 0,55 / 1,60 / 2,29 (T = 4000).

O piloto informou as previsoes P305-1 a P305-5 e P305-7. XN200 e X400 nao foram pilotadas; a P305-6 depende da (t, i) e do B* da Entrada 304, ainda nao conhecidos quando este registro foi congelado (2 de 12 celulas prontas, T = 1000, s = 1,5 e 3; os valores nao foram olhados alem do tempo de execucao e dos degraus da celula s = 1,5).

## Previsoes (7; `results/entrada305_predictions.csv`)

| id | previsao | regra |
|---|---|---|
| P305-1 | Com o modelo verdadeiro, o KG supera o Bayes-miope | KG_true - miope_true (pareado), limite inferior de 90% > 0 em >= 4 de 5 celulas |
| P305-2 | Um aprendiz heuristico consciente do horizonte captura parte nao trivial da camada do historico | (KG_true - (t, i)) / (B* - (t, i)) >= 0,25 em >= 3 de 5 |
| P305-3 | Com o modelo ajustado, o KG supera a (t, i) por dados | KG_fit3 - plugin > meia largura de 90% em >= 3 de 5 |
| P305-4 | O planejamento sobre o modelo ajustado continua acima do KG com o mesmo modelo | B*_fit3 - KG_fit3 (pareado), limite inferior > 0 em >= 4 de 5 |
| P305-5 | O KG e' pelo menos tao bom quanto o IDS | KG_true - IDS_true >= 0 em >= 4 de 5 |
| P305-6 | Onde a camada do historico e' grande, o KG realiza a maior parte dela | nas celulas da varredura com H >= 0,5, captura do KG_true >= 0,5 em >= 2/3 delas |
| P305-7 | A vantagem do KG sobre o miope cresce com o espalhamento | KG_true - miope_true maior em s = 30 que em s = 3 nos 3 orcamentos |

## Ressalvas registradas

- O KG usado e' a regra classica online: mede o valor da informacao pela melhora da decisao gulosa no nivel ATUAL multiplicada pelas decisoes restantes; nao modela a mudanca de nivel. O IDS mede a informacao sobre a acao otima no nivel atual. Sao as versoes padrao da literatura, nao variantes ajustadas ao laboratorio.
- O lancador da Entrada 304 foi trocado por `experiment/resume_cycle67_entrada304.py` (21/12/2026; chama a funcao congelada `task` sem mudanca, pula celulas prontas, roda os horizontes menores primeiro, 2 workers): os resultados por celula sao deterministicos e nao dependem da ordem.
