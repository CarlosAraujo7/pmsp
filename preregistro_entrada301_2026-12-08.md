# Pre-registro da Entrada 301 (Ciclo 64): potencial de dois lados no DE

Data: 08/12/2026. Hashes congelados em `results/entrada301_prereg_hashes.txt` ANTES de rodar. Autorizacao: trilha C do plano aprovado pelo Carlos em 08/12/2026.

## Motivacao

A terceira revisao cega mostrou que o potencial dos hospedeiros praticos era so' um limite INFERIOR (melhor acao por instancia com validacao cruzada, uma troca) e que ele nao discrimina onde os aprendizes ganham (3 de 17 contra 9 de 73; Fisher p = 0,69). Um limite inferior baixo nao prova que nao ha' nada a ganhar. Esta bateria da' um limite SUPERIOR para uma familia de politicas definida e uma politica offline com realimentacao de estado nessa familia.

## Desenho

Hospedeiro congelado de selecao de estrategias do DE/BBOB (D = 10, NP = 100, T = 1.000, cinco estrategias). Familia de dois segmentos: estrategia A nas geracoes 0 a 499, B nas 500 a 999. Em cada execucao (24 funcoes; instancias 1-5 ajuste, 6-15 teste; 3 sementes; sementes 302.000.000+) as 25 politicas rodam da MESMA execucao (numeros aleatorios comuns; bifurcacao em s = 500), de modo que qualquer politica da familia, inclusive adaptativa, obtem um dos 25 valores (`pmsp/de_bracket.py`). A diagonal reproduz exatamente as execucoes de estrategia fixa do hospedeiro (teste).

Estimandos por funcao (a funcao e' a unidade): V (politica de dois segmentos validada por funcao no ajuste), U (minimo retrospectivo por execucao), Lo (melhor por instancia com validacao cruzada entre sementes), SF (politica offline com realimentacao de estado: primeiro segmento A*, segundo escolhido por k-NN, k = 5, sobre o estado em s, treinada nas execucoes de ajuste da mesma funcao). Potencial de dois lados: Phi_lo = V - Lo, Phi_up = V - U (decadas). Margem: 0,1 decada.

## Previsoes (5, mais 1 verificacao de sanidade; `results/entrada301_predictions.csv`)

| id | previsao | regra |
|---|---|---|
| P301-1 | o limite superior e' folgado | Phi_up > 0,1 em >= 18 de 24 funcoes |
| P301-2 | o limite inferior fica abaixo da margem | Phi_lo < 0,1 em >= 20 de 24 |
| P301-3 | media do limite superior | entre 0,2 e 1,5 decada |
| P301-4 | a politica de realimentacao de estado fica dentro da margem da validada | em >= 18 de 24 |
| P301-5 | a politica de realimentacao de estado realiza menos de um quarto do limite superior | soma dos ganhos / soma de Phi_up < 0,25 |
| P301-6 | sanidade (vale por construcao, nao conta) | Phi_up >= Phi_lo nas 24 |

## Limites conhecidos

- O limite superior vale so' para a familia de dois segmentos com troca em s = 500, nao para o controle a cada geracao.
- O minimo retrospectivo inclui o ruido de execucao (o maximo de 25 resultados correlacionados), entao e' folgado por construcao; o par (Phi_lo, Phi_up) e' um intervalo, nao uma estimativa pontual.
- So' a selecao de estrategias (o controle de parametros, com 12 pares, daria 144 continuacoes por execucao e fica para a versao estendida).
- A bateria roda depois da Entrada 300, com prioridade abaixo do normal.
