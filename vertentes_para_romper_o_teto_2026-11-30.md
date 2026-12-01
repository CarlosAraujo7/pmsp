# Vertentes para romper o teto de 70 pontos (2026-11-30)

**Pedido do Carlos:** não decidir ainda pela revisão cega; achar as vertentes que tornam o trabalho **mais forte de fato**. Este documento mapeia as vertentes, com evidência de três pilotos desta rodada (um deles negativo), a literatura que muda o posicionamento, uma recomendação e o que depende dele. Tudo que é piloto é **exploratório e não registrado**; o que vira resultado do artigo será registrado antes de rodar.

## 1. Por que o teto é ≈ 70

Nas duas revisões cegas a **originalidade** ficou em 2-3 de 5 e a **significância** em 2,5-3: "nenhuma contribuição, sozinha, tem novidade de nível CEC". Os revisores pediram três coisas: explicar *por que* o aprendizado não paga, mostrar *um regime em que deveria pagar*, e ter uma afirmação **quantificada e falsificável**. O v9 entregou a segunda (o laboratório) e parte da primeira. Falta: um **resultado construtivo** (aprender *pode* pagar além do melhor competidor offline, e sob que condição) e um **critério preditivo** que valha antes de rodar o aprendiz.

## 2. O que a literatura recente muda (verificado nos resumos)

- **Biedenkapp, Dang, Krejca, Hutter, Doerr (GECCO 2022), [arXiv:2202.03259](https://arxiv.org/abs/2202.03259):** estende o benchmark de LeadingOnes para controle de parâmetros (RLS com raio de busca escolhido de um portfólio) com políticas ótimas conhecidas e testa o DDQN. **O nosso laboratório é um caso desse benchmark (portfólio {1, 2}).** A originalidade dele não pode ser "criamos o benchmark"; tem de ser o que acrescentamos: **qualidade oculta por execução** (o primeiro caso em que a inferência online é *necessária*, porque a informação não existe offline), a **escada de competidores** e o **teto bayesiano**. *Citação obrigatória no v9, hoje ausente.*
- **Antipov e Doerr (abril de 2026), [arXiv:2604.07473](https://arxiv.org/abs/2604.07473):** não há resultado teórico provando que a seleção online de algoritmos acelera de forma assintótica (salvo exemplos artificiais de hiper-heurísticas); dão o primeiro exemplo (troca entre (1+λ) EA e (1+(λ,λ)) GA em OneMax), com **regra de troca idealizada** e depois uma **regra realista**. Isso é o nosso "cronograma validado" (troca idealizada) e dá o enquadramento teórico da escada.
- **Tanabe e Fukunaga (IEEE TCYB 2020), [arXiv:2010.01035](https://arxiv.org/abs/2010.01035):** 24 métodos de controle de parâmetros × 16 operadores em 24 funções, comparados a um **oráculo**; o resumo não menciona o **par estático validado por função nem o cronograma validado**. É a lacuna do Ciclo 59.
- **Kerschke e Trautmann (Evol. Comput.), [arXiv:1711.08921](https://arxiv.org/abs/1711.08921):** a amostra para os atributos de paisagem pode ser reaproveitada como população inicial (custo de atributos desprezível).

## 3. Os três pilotos desta rodada

**P1. Um aprendiz com a estrutura certa paga além do cronograma validado (laboratório com qualidade oculta).** Aprendiz bayesiano que conhece a cadeia (as tabelas P(melhora) por nível, que ele observa) e a prévia de q, mas **não** o q da execução. Simulador conferido contra os valores exatos (60.000 execuções: aleatório 79,890 contra 79,890 exato; oráculo 90,81 ± 0,05 contra 90,73). Célula X40 (n = 100, T = 4000):

| competidor | nível final | captura da folga informada |
|---|---|---|
| aleatório | 79,9 | 0 |
| melhor ação única validada | 80,1 | 0,01 |
| mistura validada | 83,5 | 0,33 |
| melhores aprendizes genéricos (AP, PM) | 84,6 | 0,44 |
| **cronograma validado offline** | **87,5** | **0,70** |
| **aprendiz com estrutura (bayesiano / Thompson)** | **88,3-88,5** | **0,78-0,81** |
| oráculo informado (conhece q) | 90,7 | 1 |

Com n crescente a captura do melhor aprendiz com estrutura vai a **0,92 (n = 800)** e a **falta para o oráculo cai de 2,1 para 0,5 ponto**, enquanto a distância do cronograma de classe ao oráculo fica em **3,2-3,7 pontos** (a folga cresce linearmente com n). Os aprendizes genéricos capturam 0,24-0,64. **Leitura: a barreira não é informação, é estrutura.** O ganho da folga oculta é real, atingível e dominado por aprendizes que modelam o processo; os genéricos o desperdiçam.

**P2. O potencial é mensurável antes de construir o aprendiz, e é nulo nos hospedeiros práticos.** *Potencial de heterogeneidade* P_het: melhor estratégia/par **por instância** (validação cruzada nas sementes dos dois lados) menos a escolha da classe. No DE com estratégias: média −0,04 década no teste (−0,17 no ajuste), ≥ 0,1 em 3 de 24 funções; no controle de parâmetros (dados de ajuste do Ciclo 59): −0,02, ≥ 0,1 em 2-3 funções. *Folga dinâmica* P_dyn (cronograma menos par único, ajuste): +0,28 (9 funções) nas estratégias e +0,07 (5 funções) nos parâmetros. **Isso explica os resultados negativos por medida, não por história**, e a exceção da função 12 (a validação errou em 0,38 década e a folga dinâmica é +1,08). As previsões N12-N15 (Entrada 294b) foram registradas antes de existir qualquer dado de teste do controle de parâmetros: é o teste fora da amostra, no tempo, desta ideia.

**P3 (negativo). Reconhecer a classe da função a partir da população inicial não funciona.** Onze atributos baratos de 100 pontos aleatórios: acerto de 59% em 24 classes; aplicar a estratégia validada da classe reconhecida dá +0,44 a +0,49 contra +0,67 da estratégia agrupada (sem rótulo); com uma função retida é pior. Vertente **descartada** (a literatura de seleção de algoritmos usa amostras de ≈ 50·D pontos, que custariam avaliações).

## 4. Mapa de vertentes

| # | Vertente | Evidência | Custo | Efeito esperado | Risco | Recomendação |
|---|---|---|---|---|---|---|
| V1 | **Teto bayesiano e aprendiz com estrutura** no laboratório (escada com o degrau "bayesiano"; valor do aprendizado = bayesiano − cronograma; eficiência) | P1 | ~1 dia + texto | originalidade e significância **+**: transforma o resultado negativo em construtivo | "o modelo é conhecido": mitigar com prévia desconhecida (gama conjugada), prévia errada e chamar de teto | **núcleo** |
| V2 | **Potencial mensurável** (P_het, P_dyn, erro de validação) como diagnóstico prévio e **limite** do ganho de qualquer aprendiz | P2 + N12-N15 registradas | ~0,5 dia (dados existem) + texto | **preditivo e falsificável**: o pedido dos revisores | o limite pode ser violado em algumas células (relata-se) | **núcleo** |
| V3 | **Formal:** proposição de otimalidade da política míope (prova por acoplamento: o salto não depende do operador, só o instante das melhoras) + posicionamento (Biedenkapp, Antipov-Doerr) | argumento escrito abaixo | ~0,5 dia | credibilidade; remove o "verificado numericamente" | nenhum | **núcleo (barato)** |
| V4 | **Controle de parâmetros em DE** (Ciclo 59, em curso): jDE, JADE, SHADE contra a escada de pares validados | pipeline rodando; 15 previsões registradas | em curso | relevância para o CEC (hospedeiro padrão) | pode mostrar que a adaptação paga (também é resultado) | **integrar** |
| V5 | **Política treinada offline** (DAC com histórico) no laboratório: atinge o teto sem modelo à mão? | não testado | 1-2 dias | fecha com a literatura de DAC ("entre execuções, não dentro") | treino instável | opcional, depois de V1-V3 |
| V6 | **Segundo laboratório** (outra estrutura, ex.: taxa de mutação do (1+1) EA) | não testado | 2-3 dias | generalidade de "estrutura" e "potencial" | tempo | só para o periódico |
| V7 | **Abrangência em benchmarks padrão** (CEC'2017, HyFlex) | não testado | ≥ 1 semana | amplitude | o potencial pode ser ≈ 0 de novo; custo alto | periódico, baixa prioridade |
| V8 | Reconhecimento de classe (atributos da população inicial) | **P3 refutou** | — | — | — | **descartada** |
| V9 | Rota de periódico: o programa completo (V1-V7) só cabe sem limite de páginas; o CEC leva o núcleo | `journal/` já existe | — | teto mais alto | — | complementar |

## 5. Proposição (V3), com o argumento

*Laboratório com q conhecido.* Dado que uma melhora ocorre, o novo nível é i + 1 + G com G independente do operador e do tempo. Condicione numa sequência de saltos G_1, G_2, …; o nível depois de m melhoras é ℓ_m, **independente da política**. O desempenho é ℓ_{M_T}, com M_T o número de melhoras até T, e ℓ é crescente em m. Para qualquer política (aleatorizada, com memória) o tempo de espera no estado m tem probabilidade de sucesso por iteração ≤ p*(ℓ_m) = max_k P_k(ℓ_m); então é estocasticamente maior que uma Geométrica(p*(ℓ_m)), que é o tempo da política míope. Logo M_T^míope domina estocasticamente M_T^π e E[ℓ_{M_T}] é máximo para a míope, para todo horizonte. Não precisa da monotonia do valor em i, que eu não consigo provar em geral. (Vale também para o oráculo informado: ele conhece q.)

## 6. Estimativa de nota (minha, cética; o único jeito de medir é a revisão cega)

- v9 hoje: ≈ 63 (58-68).
- + V3 e a citação de Biedenkapp e Antipov-Doerr: +1.
- + V4 (controle de parâmetros integrado): +1 a +2.
- + V2 (potencial preditivo): +2 a +3.
- + V1 (teto bayesiano, aprendiz com estrutura): +3 a +4.
- **Com V1-V4 e a reestruturação: 70-74 (central 71); chance de passar de 70 ≈ 55%.** Sem V1 e V2 ficamos em 63-66. V5 e V6 somam 1-2 e não valem o risco antes do CEC.

## 7. Como cabe em 8 páginas

Tese nova: **"o potencial do aprendizado online é mensurável antes do aprendiz; onde existe, só o aprendiz com estrutura o alcança; nos hospedeiros práticos testados o potencial é nulo."** O laboratório (com o degrau bayesiano) e o potencial passam a ser o centro; o DE (estratégias e parâmetros) é a evidência prática; o escalonamento e o ALNS caem para um parágrafo e uma linha da tabela de respostas, com os detalhes no manuscrito longo. **Atenção:** os revisores elogiaram o R‖Cmax com folga real e o ALNS de terceiros como a parte mais forte da evidência; não cortar além de um resumo curto desses dois.

## 8. Decisões do Carlos

1. Aprovar o reenquadramento (título e resumo em torno de potencial e estrutura) e mover o detalhe de escalonamento para o manuscrito longo.
2. Aprovar as Fases 1-2 (V1, V2, V3), todas registradas antes de rodar, com prioridade baixa de CPU.
3. V5: sim ou não antes do CEC (minha sugestão: só se sobrar tempo depois do v10).
4. Revisão cega: depois do v10, não antes.

## 9. Atualização: resultado do Ciclo 59 e a tabela 2×2 (30/11, noite)

**Controle de parâmetros em DE (Entradas 294, 294b, 294c; 8/11, 2/4 e 5/5 previsões; total 64 de 115 em treze baterias).** Ganho sobre parâmetros aleatórios da grade de 12 pares, em décadas (unidade = a função): par validado +0,69, mistura +0,79, cronograma +0,74, jDE +0,41, JADE +0,70, SHADE +0,83. O SHADE parecia passar a escada (+0,14 sobre o par, vindo da função 21), mas **o SHADE e o JADE amostram F e CR por indivíduo de distribuições**, um espaço de ações mais rico que os 12 pares. O controle (a *distribuição estática validada*: o mesmo amostrador sem adaptação, centros ajustados por função) ganha **+0,81**, e o SHADE passa dele em só **+0,016** (IC90 [−0,14; +0,17]; a favor em 7 funções, contra em 3, e as perdas são maiores: −1,33 na f16, −1,00 na f22). Conclusão: **no controle de parâmetros o estado da arte adaptativo fica em paridade com um competidor offline de mesmo espaço de ações**; a vantagem aparente era diversidade, não aprendizado.

**Regra de protocolo que sai disso:** o competidor offline tem de ter o *mesmo espaço de ações* que o aprendiz (aqui o espaço mais rico valeu +0,13 década em média e +1,7 numa função).

**O potencial prediz *onde*, não *quanto*:** medido só no ajuste, o potencial acerta onde o SHADE ganha da escada original (ρ = +0,40), mas não limita o ganho (5 funções acima de Φ + 0,15; faltam o erro de validação e a diversidade) e, com o espaço de ações igualado, prediz só fracamente onde a adaptação ajuda além da distribuição estática (ρ = +0,25, p = 0,24; pós hoc). Portanto o texto deve vender o potencial como **diagnóstico que indica onde olhar**, não como um limite provado.

**A tabela 2×2 (potencial × estrutura do aprendiz) com a evidência de cada célula:**

| | **sem estrutura** (aprendiz genérico) | **com estrutura** (modela o processo) |
|---|---|---|
| **potencial pequeno** | seleção de estratégia em DE: 14 aprendizes ajustados, nenhum ganha do validado (−0,05 a −1,50) | controle de parâmetros em DE: SHADE e JADE em paridade com o competidor offline de mesmo espaço de ações (+0,016 e −0,112) |
| **potencial grande** | laboratório com q oculto: AP, PM, GRG capturam ≤ 0,64 da folga informada, abaixo do cronograma (0,70) | laboratório com q oculto: aprendiz bayesiano/Thompson captura 0,78-0,92, acima do cronograma |

Três das quatro células têm evidência prática ou exata; a célula "potencial grande + estrutura" só existe no laboratório. **O que falta para ela virar prática** é o que o V1 e o V5 atacam (um aprendiz com estrutura aprendida offline).
