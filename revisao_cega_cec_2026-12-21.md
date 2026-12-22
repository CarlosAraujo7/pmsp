# Quinta revisão cega do artigo do CEC (2026-12-21)

Material: `cec/cec2027_v12_anon.pdf` (v12 com as Entradas 303-305 e a Fig. 1a com o knowledge gradient, 8 páginas, md5 000b4a4d4d8c0d1d28e903429d8d0926), entregue sozinho com as instruções numa pasta isolada (`C:\cec_review_r5`). Pedido do Carlos: "Sim, atualize a figura e depois rode a quinta revisão cega" (21/12/2026). Quatro revisores de contexto limpo (modelo `opus`), mesmas lentes e âncoras das rodadas 2-4; perguntas Q2 e Q5 renovadas para a tese do v12 (a Q5 pergunta se o resultado do KG é descoberta ou consequência esperada da teoria). Instruções e registros em `revisao_cega_cec_2026-12-21_relatorios/`.

Desta vez os quatro fizeram alguma busca na web (2 a 3 verificações cada: Biedenkapp et al. 2022, Covini et al. FOGA 2025 arXiv 2507.08368, Antipov e Doerr arXiv 2604.07473). As demais citações deles são de memória e não foram verificadas.

## 1. Notas

| revisor (lente) | conteúdo | geral | teto | recomendação |
|---|---|---|---|---|
| 1 EC e hiper-heurísticas | 60 | 54 | 71 | borderline |
| 2 metodologia e estatística | 57 | 52 | 68 | weak reject |
| 3 escalonamento e PO | 60 | 52 | 71 | weak reject |
| 4 bandidos e RL | 57 | 51 | 68 | weak reject |
| **média** | **58.5** | **52.3** | **69.5** | |

Rodada 4 (v11): 59.0 / 53.3. **A nota ficou estável** (-0.5 / -1.0, dentro do ruído entre rodadas). O knowledge gradient não subiu a nota: os quatro, de forma independente, o leem como **consequência esperada da teoria** (Ryzhov, Powell e Frazier 2012; Easley e Kiefer 1988; Harrison, Keskin e Zeevi 2012) e não como descoberta. A clareza continua 2/5 em todos.

## 2. Críticas convergentes (conferidas contra o artigo)

1. **KG é esperado pela teoria** (4/4). PROCEDE. O próprio texto define o KG como o online KG de [Ryzhov 2012]. Correção de texto: enquadrar como confirmação; o novo é a medida exata e o KG com modelo ajustado.
2. **O modelo ajustado tem a mesma forma do verdadeiro (q multiplicativo), falta teste de má especificação** (4/4). PROCEDE (está nas limitações (i), mas nenhum experimento o testa).
3. **O degrau (t,i) é limite inferior (subida de gradiente), logo a camada do histórico é limite superior** (3/4). PROCEDE em parte: o refinamento para 200 blocos (<= 0.06) cobre só a resolução, não ótimos locais. Um (t,i) ótimo exato não sai por DP simples (a crença em (t,i) depende da política; é política sem memória num POMDP), mas dá para: reinícios múltiplos, enumeração exata em n pequeno, e um limite superior por relaxação de informação (Brown, Smith e Sun 2010).
4. **Laboratório pequeno: dois operadores, q escalar** (4/4); pedem um segundo laboratório com variável oculta vetorial, que muda a forma (não a escala), ou que deriva dentro da execução, onde o KG pode falhar. PROCEDE.
5. **Limite superior do DE otimista (máximo de 25 resultados ruidosos, maldição do vencedor) e restrito a uma troca** (4/4). PROCEDE (o texto diz "optimistic" mas não mede o viés). Correção barata: escolher o par em metade das sementes e avaliar na outra, ou reavaliar o par escolhido em continuações novas do ponto de bifurcação.
6. **O potencial nos hospedeiros práticos não é operacional** (Fisher p = 0.69, sem poder) (4/4). PROCEDE; o texto deve dizer "sem poder para detectar", não "não prevê".
7. **"Registered" exagera** (3/4): pedem "pre-specified (internal log)" e a contagem de previsões no texto. PROCEDE.
8. **Rótulo oculto do DE = seleção por execução conhecida** (Kostovska 2022); instâncias novas do BBOB são transformações da mesma função (4/4). PROCEDE; já é tratado como limite.
9. **Falta um aprendiz de RL profundo (DE-DDQN, PPO de DAC) no DE e no laboratório** (revisores 1, 2, 3). PROCEDE: Sharma et al. 2019 só é citado.
10. **A frase de abertura da tese é definição, não achado** (3/4). PROCEDE; suavizar.
11. **Falha do KG em n = 400 não analisada** (2/4). PROCEDE. (O revisor 3 atribuiu o -0.22 ao IDS; no artigo é o KG: erro de leitura dele.)

Pontos isolados: família de Holm não definida (revisor 2, procede); margens de equivalência sem justificativa prática (revisor 2); custo de CPU não medido (revisor 2); hospedeiros práticos perto do teto (revisor 4); o nível i já carrega informação sobre q, então "estado" também é informação da execução (revisor 2, procede e é um bom ponto conceitual).

## 3. O que os quatro pedem para subir 10 pontos (convergência)

- **Formal:** proposição que caracteriza quando a camada do histórico é zero (se e somente se existe uma política (t,i) ótima para todo q, a menos de estados inatingíveis) e como cresce com o espalhamento/orçamento; uma explicação formal de por que o KG é quase ótimo com um único braço informativo (redução a um bandido de um braço / parada ótima); ε-suficiência do estado (revisor 3).
- **Evidência:** laboratório mais rico com má especificação, onde o KG não é garantido; um hospedeiro prático com variável oculta real (plantada ou não) onde a camada do histórico é positiva e um KG ajustado offline a realiza.
- **Método:** limite superior do DE sem viés, com várias trocas; degrau (t,i) certificado.

Tetos 68-71, como na rodada 4 (69-73).

## 4. Plano proposto (aguarda o Carlos)

Camada A (texto, barata, para o CEC): enquadrar o KG como confirmação da teoria com medida exata; "registered" -> "pre-specified in an internal log" com a contagem; Fisher "sem poder"; definir a família de Holm; suavizar a frase de abertura; "two-sided" -> "for the two-segment family"; uma frase sobre n = 400 (depois de investigar).

Camada B (análises baratas sobre dados existentes): (B1) reinícios múltiplos da subida de gradiente do (t,i) e enumeração exata em uma célula pequena, para certificar o degrau; (B2) limite superior do DE sem viés por divisão de sementes (reusa as bifurcações já salvas, se as saídas por semente existirem); (B3) diagnóstico do KG em n = 400.

Camada C (experimentos novos, max 2 workers, pré-registro antes): (C1) teste de má especificação do KG ajustado (verdade aditiva, q nos dois operadores, q que deriva); (C2) proposição da camada zero e da quase otimalidade do KG com um braço informativo, com testes; (C3) segundo laboratório com variável oculta que muda a forma (RLS_k com k <= 4, q muda qual k é ótimo); (C4) DE D = 20 / aprendiz de RL profundo, para a edição especial.

Expectativa calibrada: A + B mexem pouco na nota de conteúdo (+1 a +2); C1 + C2 são o que os quatro pedem para chegar a 63-66; a nota geral continua presa à densidade (clareza 2/5).
