# Terceira revisão duplo-cega do artigo do CEC (2026-12-03)

Material: `cec/cec2027_v10_anon.pdf` (v10, 8 páginas, md5 c7bef186…, fonte no commit `d6da91f`). Quatro revisores de contexto limpo (modelo `opus`), as mesmas quatro lentes da rodada anterior (computação evolutiva e hiper-heurísticas; metodologia e estatística; escalonamento e pesquisa operacional; bandidos e aprendizado por reforço). Cada um recebeu só o PDF e um arquivo de instruções numa pasta isolada. Pedido do Carlos: avaliar e dar uma nota. Duas notas por revisor: **conteúdo e novidade** (comparável à rodada 2) e **geral de revisor do CEC**, com clareza (comparável à rodada 1); nota 0-100 com 65 = weak accept; teto depois das melhorias; propostas de método, formalismo e evidência. Os relatórios completos estão em `revisao_cega_cec_2026-12-03_relatorios/`. **Nenhum revisor usou busca na web**: as citações são de memória e precisam de verificação antes de entrarem no artigo.

## Veredictos

| Revisor | Lente | Conteúdo e novidade | Geral | Teto | Relev. | Orig. | Solidez | Aval. | Signif. | Clareza | Recomendação | Conf. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | EC, hiper-heurísticas | **56** | 52 | 68 | 5 | 3 | 3 | 3 | 3 | 2 | weak reject | 4/5 |
| 2 | metodologia e estatística | **55** | 50 | 67 | 4 | 2 | 3 | 3 | 2 | 2 | weak reject | 4/5 |
| 3 | escalonamento e OR | **55** | 51 | 67 | 4 | 3 | 3 | 3 | 3 | 2 | weak reject | 4/5 |
| 4 | bandidos e RL | **54** | 50 | 67 | 4 | 2 | 3 | 3 | 3 | 2 | weak reject | 4/5 |
| **Média** | | **55,0** | **50,8** | **67,3** | 4,25 | 2,5 | 3,0 | 3,0 | 2,75 | 2,0 | | |

Comparação com as rodadas anteriores:

| Rodada | Documento | Nota | Teto | Orig. | Solidez | Aval. | Signif. |
|---|---|---|---|---|---|---|---|
| 1 (18/11), com escrita | v6 | geral 57, 56, 55 (média 56) | — | 3 | — | — | 3 |
| 2 (22/11), só conteúdo | v7 | conteúdo 56, 60, 57, 60 (média **58,3**) | 71 | 2,25 | 3,5 | 3,5 | 2,5 |
| **3 (03/12)** | **v10** | conteúdo **55,0**, geral **50,8** | **67,3** | 2,5 | 3,0 | 3,0 | 2,75 |

## Leitura

1. **A nota não subiu: caiu.** O conteúdo (55,0) ficou abaixo da rodada 2 (58,3) e a nota geral (50,8) abaixo da rodada 1 (56), apesar dos ciclos 59 a 62. Solidez e avaliação perderam 0,5; a clareza ficou em 2 de 5 nos quatro.
2. **A minha estimativa de 72 (01/12) estava 17 pontos acima.** Para o v9 eu tinha estimado 63 e os revisores deram 58: o desvio é sistemático e a revisão cega é a única calibração confiável. **Nota calibrada hoje: ≈ 55 (conteúdo) e ≈ 51 (geral); teto 67 se as melhorias forem bem feitas.**
3. **Por que caiu:** (a) afirmações além da evidência no resumo ("nada a ganhar" em 73 de 90 células, "paridade" do SHADE, "previsões registradas"); (b) o resultado central do laboratório (aprendizes com estrutura passam o cronograma) é visto como "por construção" e contra um competidor offline fraco; (c) a Fase 3 é seleção por execução da literatura (novidade 1,5 a 2); (d) densidade: cinco tabelas e duas figuras em oito páginas, vocabulário interno ("Entrada 297", "compromisso agrupado"); (e) o potencial prático é um limite inferior com margens por hospedeiro.
4. **Convergência.** Os quatro pedem as mesmas coisas, quase com as mesmas palavras: (i) um **competidor offline com realimentação de estado** e um **aprendiz que aprende a estrutura** (separar estrutura de informação de modelo); (ii) o **teto bayesiano exato** sob observação parcial; (iii) um **potencial de dois lados** (limite superior, não só inferior) com sensibilidade à margem; (iv) **hospedeiros com folga real** e medida absoluta da folga; (v) um **teste fora da família** com recusa de risco; e (vi) **recentrar em uma afirmação** e cortar o censo de hospedeiros.

## O que os revisores elogiam (preservar)

Os valores exatos do laboratório conferidos contra a simulação (os quatro); o controle de paridade do espaço de ações (SHADE contra a distribuição estática validada: "exatamente o controle certo", R3 e R1); o desenho pareado por bifurcação do estado na Fase 3 (R2, R3, R4); a confirmação em instâncias novas com modelos congelados; o diagnóstico do aprisionamento do Q-Learning pela ordem (R1, R2, R4); a franqueza das limitações (leave-one-function-out, previsões pós hoc marcadas).

## Novidade por contribuição (nota 1-5 de cada revisor)

| Contribuição | R1 | R2 | R3 | R4 | Anterioridade apontada (de memória, não verificada) | O que sobra |
|---|---|---|---|---|---|---|
| C1 auditoria (escada, potencial, eficiência) | 2,5 | 2 | 2,5 | 2 | eficiência = "gap fechado" VBS/SBS (Rice 1976; Bischl et al. 2016, ASlib); potencial de troca (Vermetten et al. 2019, 2020; já citados); Tanabe e Fukunaga 2020 (citado); Karafotias 2015; Francesca 2011 | regra de paridade do espaço de ações; potencial medido antes do aprendiz |
| C2 laboratório e proposição | 3 / 2 | 2,5 | 3 | 2,5 | Doerr, Doerr e Yang (TCS 2020) e Böttcher, Doerr e Neumann (PPSN 2010) **(não citados)**; Biedenkapp 2022 (citado); latent MDP (Doshi-Velez e Konidaris 2016); posterior sampling (Russo e Van Roy 2014); aprendizado incompleto do míope bayesiano (Rothschild 1974; Easley e Kiefer 1988; Harrison, Keskin e Zeevi 2012) | variável oculta por execução com valores exatos |
| C3 auditoria do potencial | 2,5 | 2,5 | 2,5 | 3 | Turkeš 2021; Alanazi e Lehre 2014; Tanabe e Fukunaga 2020 | contagem entre hospedeiros; SHADE contra a distribuição validada |
| C4 rótulo oculto no DE | 2 | 1,5 | 2 | 2 | Kostovska et al. 2022 (citado); ELA e identificação de funções BBOB (Mersmann 2011; Kerschke e Trautmann 2019; Renau 2021) | custo zero da sonda; contabilidade potencial e eficiência |

## Pontos de solidez, por concordância (conferidos por mim)

| # | Ponto | Quem | Conferência | Correção |
|---|---|---|---|---|
| S1 | "Nada a ganhar" / "potencial nulo" sai de um **limite inferior** (heterogeneidade por instância e uma troca) e a Tabela II mostra o aprendiz além da margem em 9 das 73 células "sem potencial" | 4 de 4 | **Confirmado**: a limitação (ii) já admite que o potencial prático não limita o ganho | dizer "sem potencial detectável por oráculos por instância e de uma troca"; ponte de dois lados (S4) |
| S2 | O potencial **não discrimina** nos hospedeiros práticos | R2, R3, R4, R1 | **Confirmado e medido por mim**: 3 de 17 células com potencial contra 9 de 73 sem (Fisher p = 0,69; razão de chances 1,5); por hospedeiro: parâmetros DE 2/5 contra 5/19, estratégias DE 0/0 contra 4/24, escalonamento 1/12 contra 0/30. O 0,40 do SHADE e o 0,82 do rótulo valem onde o potencial é exato ou da mesma família | não vender o potencial como preditor nos práticos |
| S3 | Margens por hospedeiro, sem sensibilidade | R2, R4 | **Medido por mim**: sem potencial em 71, 73 e 84 de 90 com margem ×0,5, ×1 e ×2; além da margem em 9, 9 e 4. A conclusão "a maioria não tem potencial detectável" é robusta; o 73 não é propriedade do hospedeiro | relatar a faixa 71-84 |
| S4 | Previsão circular no rótulo do DE | R2, R3 | **Confirmado**: o potencial (ajuste) e o ganho (teste) são o mesmo vão por função em dois conjuntos de instâncias; o ρ = 0,82 mede estabilidade entre instâncias | teste fora da família, registrado publicamente |
| S5 | "Paridade" do SHADE contra a regra de equivalência do próprio artigo | R2 | **Confirmado**: IC90 [−0,14; +0,17] não cabe em ±0,1 | trocar por "sem diferença detectável; intervalo mais largo que a margem" |
| S6 | Estrutura confundida com **informação de modelo**; falta competidor offline com realimentação de estado, aprendiz de estrutura aprendida e aprendiz de mesma informação | 4 de 4 | **Confirmado, e testado nesta rodada** (seção seguinte): a melhor política offline de `(t, i)` iguala os aprendizes | nova bateria do laboratório |
| S7 | O oráculo informado não é o teto sob observação parcial; falta o ótimo bayesiano | R4 | **Confirmado e calculado nesta rodada** (`pmsp/lo_bamdp.py`) | eficiência em relação ao teto bayesiano |
| S8 | Teto/folga nos hospedeiros de escalonamento sem medida absoluta | R3 | **Procede como falha de apresentação**: o v7 e o v9 diziam que o aleatório está no limite inferior em 7 a 96% das execuções das classes sintéticas e que o R‖Cmax tem folga por instância de 1,5 a 2,8 pp com uma semente (0,43 a 1,60 com validação cruzada) e o ALNS fica 1,89 a 2,51% acima das melhores soluções conhecidas [corrigido em 09/12/2026]; o v10 cortou isso | restaurar e pôr a folga absoluta por célula na Tabela II |
| S9 | Rótulo do DE: concentração, família fechada, "explorar não compensa" só para uma sonda | 4 de 4 | **Confirmado** (já declarado: previsão D9 falhou, LOFO até −5,6 décadas) | suavizar; teste fora da família com recusa (abster-se se a entropia a posteriori for alta) |
| S10 | Proposição já conhecida (otimalidade da escolha que maximiza a probabilidade de melhora) | 4 de 4 | **Confirmado**: Böttcher, Doerr e Neumann 2010 e Doerr, Doerr e Yang 2020 não estão citados | citar (verificando), reapresentar como extensão de orçamento fixo e acrescentar o caso oculto (aprendizado incompleto do míope; ótimo bayesiano) |
| S11 | "Previsões registradas" (96 de 152) usado como retórica | 4 de 4 | **Confirmado**: 63% sem taxa-base é ininterpretável | tirar do resumo; transparência no texto; lista completa no apêndice |
| S12 | Células pseudo-replicadas; a função como unidade | R1, R2, R4 | **Confirmado** | inferência por hospedeiro e modelo hierárquico |
| S13 | Aprendizes genéricos sem o nível como estado | R1 | **Confirmado** | aprendiz de mesma informação (bandido contextual com o nível) |
| S14 | Confusão com o crédito desalinhado | R1, R3 | **Parcial**: há controles com crédito alinhado (Entrada 291: paridade no máximo), mas o v10 os comprime em uma frase | tornar explícito |
| S15 | Generalidade do DE (D = 10, um operador) | R1 | **Confirmado** (limitação) | varredura de D e orçamento, L-SHADE: versão estendida |
| S16 | Densidade (clareza 2 de 5) | 4 de 4 | **Confirmado** | recentrar e cortar |

## O achado desta rodada: a escada de informação do laboratório (exato, exploratório)

A crítica mais séria (R4, e em parte R1, R2 e R3) é que o cronograma por tempo é um competidor offline fraco: uma política offline que usa o **tempo e o nível** (`π(t, i)`) já carrega informação sobre a qualidade oculta (o nível alcançado no instante t é informativo). Calculei exatamente (n = 100; `analysis/pilots_20261203/`, `pmsp/lo_bamdp.py`, `tests/test_lo_bamdp.py`): (a) a melhor política `(t, i)` por subida de gradiente exata (gradiente conferido por diferenças finitas), e (b) o **ótimo bayesiano** (programação dinâmica sobre `(t, nível, crença sobre q)`; a grade da crença converge: o erro de G = 30 para G = 60 é de 0,07 a 0,09 e o valor exato fica ≈ 0,03 abaixo do de G = 60). Valores esperados do nível final (% de n; aprendizes por simulação, erro-padrão 0,1 a 0,2):

| célula | aleatório | cronograma | **melhor (t, i) offline** | Thompson | Bayes míope | **ótimo bayesiano (B\*)** | oráculo informado |
|---|---|---|---|---|---|---|---|
| X10 (T = 1.000) | 32,50 | 38,54 | **39,76** | 39,38 | 39,70 | **40,30** | 41,49 |
| X25 (T = 2.500) | 62,49 | 67,13 | **69,33** | 69,23 | 69,45 | **70,40** | 71,77 |
| X40 (T = 4.000) | 79,89 | 87,43 | **88,66** | 88,63 | 88,87 | **89,54** | 90,73 |
| XN200 (n = 200, T = 16.000) | 79,93 | 87,93 | **89,75** | 89,74 | 89,37 | **90,58** (G = 30) | 91,25 |

Leitura (X40; os outros dois cenários têm a mesma forma):

1. A escada tem quatro degraus de informação: **tempo** (cronograma 87,43) → **estado** (política `(t, i)`, 88,66, +1,23) → **histórico** (ótimo bayesiano, 89,54, +0,88) → **q oculto conhecido** (oráculo, 90,73, +1,19). O último degrau (1,19 ponto) é **custo de informação irredutível**: nenhum aprendiz o realiza.
2. **O ganho dos aprendizes sobre o cronograma é quase todo realimentação de estado**, que uma política offline treinada com o modelo entrega sem aprender nada durante a execução: a melhor `(t, i)` (88,66) iguala o Thompson (88,63) e fica 0,21 abaixo do Bayes míope (88,87). Em X10 a `(t, i)` (39,76) supera os dois aprendizes.
3. **O ganho que só aprendizado em execução pode dar** (B\* menos a melhor `(t, i)`) é de 0,55 (X10), ≈ 1,1 (X25) e 0,88 ponto (X40); o Bayes míope captura 0,21 do último (24%), o Thompson −0,03.
4. Em relação ao potencial **realizável** (B\* menos o cronograma): a `(t, i)` realiza 58 a 69%, o Bayes míope 66 a 71% e o Thompson 47 a 64%. A "eficiência de 0,25 a 0,44" do v10 media contra o oráculo informado, que inclui o custo de informação irredutível.
5. **O resultado do v10 ("só um aprendiz com estrutura que explora passa o melhor cronograma") continua verdadeiro, mas o cronograma não é o competidor certo pela regra de paridade do próprio artigo:** o competidor offline de mesmo espaço de ações inclui a política com realimentação de estado. Contra ela o ganho dos aprendizes em n = 100 é de −0,4 a +0,2 ponto. Isso muda a manchete do laboratório de "aprendizes com estrutura vencem" para "**o que o aprendizado em execução acrescenta além de uma política offline com realimentação é pequeno e limitado pela informação que a execução revela**".
6. **Ressalvas:** (a) a `(t, i)` ótima usa o modelo e a prévia (como os aprendizes), é um limite superior do que uma afinação offline por dados alcançaria (uma política validada precisa de poucos parâmetros); (b) é exploratório e não registrado; (c) em n maior a informação por execução cresce: **em n = 200 o resultado se mantém** (melhor `(t, i)` 89,75, Thompson 89,74, Bayes míope 89,37, B\* 90,58 com G = 30: o ganho só de aprendizado em execução é de 0,84 ponto e nenhum aprendiz o captura; a `(t, i)` e o Thompson realizam 68 a 69% do potencial realizável de 2,65 pontos, o Bayes míope 54%); n = 400 está em cálculo (só o teto bayesiano; a `(t, i)` com T = 64.000 não coube); o Thompson ganhava +2,5 pontos do cronograma em n = 400 e +3,3 em n = 1.600, e saber se uma política offline de estado acompanha isso é a pergunta da bateria do laboratório 2.

## Plano de melhoria

**Recentrar o artigo em uma afirmação** (R1, R3 e R4 convergem): *"o que o aprendizado online pode acrescentar além do melhor competidor offline de mesmo espaço de ações é o valor da informação que a execução revela sobre uma variável oculta; medi-lo antes de construir o aprendiz exige uma escada de informação (tempo, estado, histórico, oculto) e um potencial de dois lados."* O laboratório vira a prova exata (escada, ótimo bayesiano, aprendizado incompleto do míope, decomposição do potencial); o DE e o escalonamento são a verificação prática; o rótulo do DE é um caso em que a variável oculta é a classe. Corta-se o censo de hospedeiros para uma frase e uma tabela suplementar.

| Trilha | O que fazer | Esforço | Efeito esperado | Risco |
|---|---|---|---|---|
| **A. Higiene das afirmações** | suavizar o resumo e a discussão (S1, S5, S9, S11); citar Doerr-Doerr-Yang, Böttcher-Doerr-Neumann e a literatura de aprendizado incompleto depois de verificar (S10); restaurar a folga absoluta (S8); frase de sensibilidade à margem e do teste de discriminação (S2, S3); crédito alinhado explícito (S14); definir os termos uma vez; cortar a densidade (S16) | 2 a 4 dias, sem rodar nada | clareza e solidez: +3 a +5 | nenhum |
| **B. Laboratório 2 (registrar antes)** | escada de informação exata (tempo, estado, histórico, oculto) para n = 100, 200, 400; aprendiz de **estrutura aprendida** (EM nas execuções de ajuste); aprendiz de **mesma informação** (bandido contextual com o nível); eficiência contra B\*; resultados formais: aprendizado incompleto do míope bayesiano e decomposição do potencial | ~1 semana | é a contribuição mais forte e a que os quatro pedem: +5 a +10 | o ganho em execução pode ser pequeno também em n grande: é resultado, e muda o título |
| **C. Potencial de dois lados** | limite superior por oráculo retrospectivo com números aleatórios comuns (DE: os estados bifurcados já existem) e uma política offline com realimentação de estado (DAC) treinada por CMA-ES por função; tabela II com sensibilidade à margem e inferência por hospedeiro | 1 a 2 semanas | torna o resultado negativo defensável: +4 a +5 | o limite superior pode ser largo; a política DAC pode mostrar potencial de estado nos hospedeiros práticos |
| **D. Hospedeiros novos (versão estendida)** | escalonamento e VRP com folga real, ALNS com pontuação padrão e aceitação por recozimento, rótulo do DE fora da família com recusa, varredura de D e orçamento com L-SHADE, hospedeiro prático com variável oculta plantada | semanas | versão da edição especial | custo |

**Estimativa de nota depois de A + B + C bem feitas e do recentramento:** conteúdo 62 a 67 (os tetos dos revisores são 67 a 68), geral 57 a 62; a chance de chegar a 65 ou mais na nota geral é de uns 25 a 35%. O CEC (28/02/2027) fica como marco; a versão para a edição especial (18/04/2027) é onde a trilha D e o programa completo cabem.

## O que precisa da decisão do Carlos

1. Aprovar o recentramento ("valor da informação no controle de operadores") e as trilhas A, B e C, com a bateria do laboratório 2 registrada antes de rodar.
2. Aprovar a verificação das citações novas (busca na web; nenhum revisor fez) antes de entrarem no texto.
3. Dizer se commito a documentação desta rodada (síntese, relatórios, plano de destino, o teto bayesiano e os testes): fica local até o seu OK.
4. As pendências dele: coautor, Zenodo, financiamento, redação da divulgação de IA (o CEC exige divulgação nos agradecimentos), e se manda o e-mail aos editores da edição especial.
