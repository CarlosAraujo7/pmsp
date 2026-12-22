# Sexta revisao cega do artigo do CEC (2026-12-22)

Material: `cec/cec2027_v13_anon.pdf` (v13 com E306-E308 e o corolario C2, 8 paginas, rebuild md5 66dd2755cab1a8d296cee5bb645ee3c3), sozinho com as instrucoes na pasta isolada `C:\cec_review_r6`. Pedido do Carlos: "Sim, pode rodar a sexta revisao cega do v13" (22/12/2026). Quatro revisores de contexto limpo (opus), mesmas lentes e ancoras das rodadas 2-5; so a Q5 foi renovada para a tese do v13. Registros em `revisao_cega_cec_2026-12-22_relatorios/`. Nenhum revisor fez busca na web nesta rodada (2 chamadas de ferramenta cada: instrucoes + PDF); as citacoes deles sao de memoria.

## 1. Notas

| revisor (lente) | conteudo | geral | teto | recomendacao |
|---|---|---|---|---|
| 1 EC e hiper-heuristicas | 58 | 51 | 68 | weak reject |
| 2 metodologia e estatistica | 58 | 52 | 69 | weak reject |
| 3 escalonamento e PO | 57 | 51 | 68 | weak reject |
| 4 bandidos e RL | 58 | 51 | 69 | borderline |
| **media** | **57.75** | **51.25** | **68.5** | |

Rodada 5 (v12): 58.5 / 52.3 (tetos 68-71); rodada 4 (v11): 59.0 / 53.3. **Estavel (-0.75 / -1.05), dentro do ruido entre rodadas, com variancia entre revisores menor que nunca (57-58).** As camadas A-C nao moveram a nota: os quatro leem o KG, a falha sob ma especificacao e o reparo por EM como **consequencias esperadas da teoria** (Ryzhov 2012; Easley-Kiefer 1988; projecao KL de Berk 1966; flexibilidade de misturas), o corolario como quase tautologico, e o segundo laboratorio ainda como "dois operadores, um escalar". Clareza 2/5 em todos; significancia caiu para 2/5 em tres.

## 2. Criticas convergentes (conferidas contra o v13)

1. **KG, ma especificacao e EM sao confirmacoes da teoria** (4/4). PROCEDE; o texto ja enquadra o KG assim; falta enquadrar tambem E307/E308.
2. **O corolario caracteriza O=S, nao B=S** (4/4; os revisores 2 e 3 dizem que "zero exactly when" aparece na tese). PROCEDE EM PARTE: a frase "zero exactly when" estava na MINHA pergunta Q5, nao no artigo; o artigo diz "O=S, and so B=S, if and only if ...", que e correto no sentido O=S mas pode ser lido como iff para B=S. O sentido "B=S => politica comum" e falso em geral (B=S com O>S quando a historia nao informa a tempo). Correcao: reescrever e, se possivel, provar o iff correto para B=S (F2: B=S sse, em quase toda historia alcancavel sob a melhor (t,i), a acao posterior-otima coincide com pi(t,i)).
3. **Falta um resultado formal com conteudo: como a camada escala com n e com o espalhamento** (4/4, o pedido no 1 para +10). PROCEDE. Candidatos: (B-S)/n -> const > 0 sse os limiares miopes diferem; B-S = Theta(sigma^2) para q = exp(sigma Z); B-S <= C (q_hi-q_lo) ...
4. **A camada nunca e mostrada num hospedeiro pratico; falta um diagnostico pre-execucao a partir das execucoes de afinacao** (4/4). PROCEDE. Proposta convergente: ajustar o modelo latente por EM nas execucoes de afinacao e estimar a camada (B_fit - S_fit, ou a matriz de perdas cruzadas E_q[max V_q] - max E_q[V_q]) antes de construir o aprendiz; validar no laboratorio e num hospedeiro.
5. **DE censurado: 13 funcoes no piso = "sem folga", nao "sem potencial"; uma troca so; D=10 com orcamento generoso** (4/4). PROCEDE. Correcao de texto barata; evidencia: D=20/40 com orcamento apertado, tres segmentos, ERT.
6. **O competidor validado do DE conhece a funcao** (revisores 2, 3; 1 indiretamente). PROCEDE; o texto deve dizer isso na frase do resumo sobre "matched offline competitors".
7. **Laboratorio pequeno: dois operadores, q escalar, tres atomos; "small" e escolha de desenho** (4/4). PROCEDE. Pedem k>=3 operadores, q vetorial que permuta o melhor operador por nivel, q nao estacionario, ou segunda familia (OneMax / W-model).
8. **KG piora com n (n=400 empata ou perde); resumo deveria dizer n<=200** (revisores 1, 2). PROCEDE (o resumo diz "four of five cells").
9. **SHADE "no detectable difference" = inconclusivo, nao paridade** (revisores 2, 3). PROCEDE; o texto ja diz "interval wider than the margin" (o revisor 1 leu errado "inside"); trocar para "inconclusive".
10. **"Form-free" exagera: presume classe latente discreta** (revisor 3). PROCEDE; dizer "a latent-class model with no assumed functional form".
11. **Contagem de previsoes nao e evidencia inferencial; registro interno sequencial** (4/4). PROCEDE; apresentar como dispositivo de transparencia.
12. **Razoes de captura sem intervalo** (revisor 2). PROCEDE; bootstrap/Fieller e barato.
13. **Limite superior sem calibracao nula do max de 25** (revisor 3). PROCEDE; permutacao sobre dados existentes.

Pontos isolados: erro de estimacao do modelo da mesma ordem da camada em c=0.1 (revisor 2, procede); indice de Gittins/Bradt-Johnson-Karlin como comparador teorico (revisor 4); limite dual por relaxacao de informacao com penalidade (revisor 2); duvida sobre as reimplementacoes de SaDE (revisor 3); pseudo-replicacao no Fisher (revisor 3, ja dito descritivo).

## 3. Leitura

O teto de conteudo (68-69) e o mesmo das rodadas 4-5, e a nota nao se move com mais evidencia do mesmo tipo (laboratorio de dois operadores + KG). Os quatro dizem, com palavras diferentes, que o que falta e uma de duas coisas: (a) uma LEI (teorema de escala da camada com n e espalhamento) ou (b) um DIAGNOSTICO operacional, estimado nas execucoes de afinacao, que preveja a camada e seja confirmado fora do laboratorio. O resto (DE censurado, corolario, intervalos) e higiene.

## 4. Plano proposto (aguarda o Carlos)

Camada A (texto, barata): reescrever o corolario (O=S sse politica comum; implica B=S; o converso para B nao vale em geral) e, se sair, a versao iff para B=S; "form-free" -> "with no assumed functional form"; SHADE "inconclusive"; resumo "for n <= 200"; DE: "13 functions have no headroom" e "the validated competitor knows the function"; contagem de previsoes como transparencia; enquadrar E307/E308 como confirmacao com medida exata.

Camada B (analises sobre dados existentes): (B1) intervalos bootstrap das razoes de captura; (B2) calibracao nula por permutacao do limite superior do DE; (B3) estimador pre-execucao da camada no laboratorio (matriz de perdas cruzadas e B_fit - S_fit a partir do EM com 100/250/500 execucoes de afinacao), comparado com a camada verdadeira nas celulas de E305/E307/E308.

Camada C (novo, max 2 workers, pre-registro antes): (C1) escala da camada: B-S por n (100..1600, com DP aproximada de crenca se preciso) e por sigma, com proposicao do limite (B-S)/n e da ordem sigma^2 provada ou verificada; (C2) laboratorio com k=3 operadores e q vetorial que permuta o melhor operador por nivel; (C3) DE D=20 com orcamento apertado e tres segmentos (o antigo C4), com o diagnostico de B3 aplicado.

Expectativa calibrada: A+B: +0 a +1 (higiene). B3+C1 sao os itens que os quatro dizem valer +4 a +6 cada; realisticamente a media de conteudo iria a 61-63 se der certo. Nota geral presa a clareza 2/5 (densidade).
