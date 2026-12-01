# Resultados e contribuições (2026-11-30, depois das Fases 1 e 2)

**Ordem combinada com o Carlos:** primeiro os resultados e as contribuições, depois decidimos o destino (CEC ou a chamada especial). Este documento é a base para essa decisão. Estado: tudo registrado no diário (Entradas 286 a 296), 1.722 testes passam, **nada commitado depois de `8ce9f8e`**.

## 1. A tese reenquadrada

> **O potencial do aprendizado online é mensurável antes de construir o aprendiz. Onde existe, só um aprendiz com estrutura (e que explore) o realiza, e pode superar o melhor competidor offline; os aprendizes genéricos, inclusive o estado da arte (SHADE), não. Nos hospedeiros práticos testados o potencial é, em geral, nulo.**

Estrutura do argumento: (a) **potencial** (o que o oráculo informado ganha além do melhor competidor offline, no mesmo espaço de ações), (b) **estrutura** do aprendiz, (c) **competidor offline** como escada (ação, mistura, cronograma, distribuição) validada em execuções separadas.

## 2. Resultados

| # | Resultado | Evidência | Nível |
|---|---|---|---|
| R1 | No laboratório com qualidade oculta, o aprendiz com estrutura (Bayes/Thompson) **supera o cronograma validado offline** em todas as 7 células com potencial: **+0,69 a +3,31 pontos** (pareado, IC90 de ±0,1 a ±0,2); no teto (X60) não há ganho (−0,03 ± 0,04) | Entrada 295, 12/13 previsões; pareamento verificado exato | registrado, exato |
| R2 | A vantagem **cresce com a informação por execução**: +1,11, +1,82, +2,47, +2,81, +3,31 para n = 100, 200, 400, 800, 1600; eficiência (fração do potencial além do cronograma que ele realiza) **0,35 → 0,89**; falta para o oráculo 2,10 → 0,41, com a distância cronograma-oráculo fixa em 3,2-3,7 | idem | registrado, exato |
| R3 | Os aprendizes **genéricos** capturam 0,40-0,64 da folga informada e ficam abaixo do cronograma; o Thompson passa o melhor deles por **2,5 a 4,4 pontos** | idem (o "melhor genérico" é otimista: melhor de ~17 variantes no teste) | registrado |
| R4 | **Robustez:** sem conhecer a prévia nem o suporte de q (prévia errada, grade fina sem os valores verdadeiros), o Thompson mantém **+0,9 a +2,3**; o Bayes-míope, que para de usar o único operador informativo, fica **pior que o cronograma** (−0,27 e −0,11) | idem | registrado |
| R5 | **Proposição:** a política míope maximiza o nível esperado para todo horizonte e toda política com memória (prova por acoplamento; verificada contra 7 políticas ponto a ponto e 1.500 aleatórias) | Entrada 295b, 3 testes | provado e testado |
| R6 | **Controle de parâmetros em DE:** SHADE e JADE ficam em **paridade** com o competidor offline de mesmo espaço de ações (a distribuição estática validada: +0,81 contra SHADE +0,83, diferença +0,016, IC90 [−0,14; +0,17]); a vantagem sobre os 12 pares fixos era diversidade de parâmetros | Entradas 294 e 294c, 8/11 e 5/5 | registrado |
| R7 | **Seleção de estratégia em DE:** 14 aprendizes ajustados por função, nenhum ganha do validado (−0,05 a −1,50 década); o rótulo da função vale +0,47 década | Entrada 293, 6/9 | registrado |
| R8 | **Potencial nos hospedeiros práticos:** em 73 de 90 células (DE estratégias, DE parâmetros, P‖Cmax) não há potencial mensurável (< 1 margem); nelas o aprendiz representativo passa o competidor além da margem em 12%; no laboratório, em 7 de 7 células com potencial | Entrada 296 | reanálise descritiva |
| R9 | **Negativos úteis:** reconhecer a classe da função com 100 pontos aleatórios dá 59% de acerto e perde para a estratégia agrupada; o potencial medido no ajuste prediz *onde* o SHADE ganha (ρ = +0,40) mas **não** limita o ganho (N15 falhou) | piloto; Entrada 294b, 2/4 | registrado |

Previsões registradas: **76 de 128** (59%) em quatorze baterias; as falhas estão no diário.

## 3. Contribuições (o que o artigo pode afirmar) e a anterioridade

| # | Contribuição | Anterioridade e o que é novo | Força |
|---|---|---|---|
| C1 | **Extensão do benchmark de LeadingOnes para DAC com qualidade oculta por execução**, com valores exatos, oráculo informado e a escada de competidores: o primeiro caso em que a inferência online é *necessária* | Biedenkapp et al. 2022 fazem o benchmark sem tipo oculto e testam DDQN offline; Antipov e Doerr 2026 dão a teoria da troca idealizada. Novo: tipo oculto, escada, teto bayesiano | média-alta |
| C2 | **Potencial, eficiência e a regra de paridade do espaço de ações** como estimandos de auditoria, medidos antes do aprendiz | Componentes conhecidos (oráculo, gap, base ajustada); novo: potencial decomposto e a regra de paridade (o espaço mais rico valeu +0,13 década em média e +1,7 numa função) | média |
| C3 | **"Estrutura, não informação":** o aprendiz que modela o processo e explora realiza até 89% do potencial e supera o melhor cronograma offline; os genéricos, incluindo o estado da arte, não | A ideia (controle adaptativo bayesiano) é clássica; novo é medi-la contra o teto exato, mostrar a escala com n e a fragilidade sem exploração | média-alta |
| C4 | **Proposição de otimalidade míope** com prova por acoplamento e verificação | Conhecido o caso do tempo até o ótimo (Böttcher, Doerr, Neumann); novo: horizonte fixo, políticas com memória | baixa-média, rigorosa |
| C5 | **Auditoria prática** em DE (estratégias e parâmetros) e escalonamento/roteamento: nenhum aprendiz passa o competidor offline de mesmo espaço de ações | Replica Francesca 2011, Yuan 2014, Turkeš 2021; novo: SHADE contra distribuição estática validada | baixa-média (robusta) |
| C6 | **Pacote reprodutível** (previsões e hashes antes de rodar, auditoria numérica, 1.722 testes) | qualidade | n/a |

## 4. Limites que o artigo precisa declarar

1. O aprendiz com estrutura **conhece o modelo**: é um teto e um princípio de projeto, não um método implantável. A célula "potencial grande + estrutura" **só existe no laboratório**; nos hospedeiros práticos o potencial é nulo.
2. O laboratório tem dois operadores e uma qualidade oculta escalar.
3. O potencial prático é um limite inferior proxy (não inclui o erro de validação do competidor offline nem a diversidade de parâmetros) e **não limita** o ganho (N15).
4. O "melhor aprendiz genérico" é otimista para o lado genérico; as funções BBOB são a unidade (24), e as médias são carregadas por poucas funções.
5. JADE, SHADE e jDE são reimplementações minhas sobre um operador comum.

## 5. Estimativa de nota (minha, cética)

Com R1-R6 no centro e o reenquadramento: **≈ 70-73** (faixa 65-77); antes das Fases 1-2 eu estimava 63 (58-68). A chance de passar de 70 sobe de ≈ 40% para ≈ 55-60%. O que mais faltaria para 75+: **um caso prático em que o potencial seja grande e um aprendiz com estrutura aprendida o realize** (o hospedeiro de DE com a função oculta, abaixo) e a revisão independente. O único jeito de medir é a revisão cega, que o Carlos preferiu adiar.

## 6. O que fazer a seguir (decisões do Carlos)

1. **Fase 3 candidata: DE com a classe da função oculta.** No problema de caixa-preta o rótulo da função é desconhecido; o competidor offline realista é o *agrupado* (sem rótulo), e o potencial é o valor do rótulo (+0,47 década em estratégias). O aprendiz com estrutura seria: perfis de resposta por classe aprendidos offline + inferência online da classe numa fase de sonda curta (usando o *feedback da execução*, já que reconhecer pela amostra inicial falhou). É a versão prática do R3 e a peça que falta para a quarta célula. Registro e rodo se você autorizar.
2. **Escrever o v10** com o reenquadramento (figuras: a escada com o degrau "com estrutura", a eficiência contra n, a tabela de potencial, o 2×2). Posso começar já, no formato do CEC (8 páginas), e adaptar ao destino depois.
3. **Destino (adiado):** a busca inicial não achou a chamada "Metaheuristics for Shaping and Optimizing a Sustainable Future" com esse título exato (há chamadas MDPI de metaheurísticas em *Algorithms* e *Sustainability*). Quando chegarmos a esse ponto preciso do link ou do periódico para checar escopo, prazo, formato e a regra para versão estendida de artigo de conferência.
4. **Commit e push** do Ciclo 59, das Fases 1-2 e dos documentos (tudo local). Peço o seu OK.
