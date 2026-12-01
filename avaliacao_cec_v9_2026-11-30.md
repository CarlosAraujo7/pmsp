# O v9 como rascunho principal do CEC: contribuições e nota estimada (2026-11-30)

**O que este documento é.** Uma estimativa **minha**, feita como revisor cético, do rascunho `cec/cec2027_v9.tex` (8 páginas, commit 8ce9f8e). **Não é uma revisão independente.** O histórico de calibração do projeto manda desconfiar de qualquer nota minha: a autoavaliação chegou a 84,6 quando a calibrada era ≈ 72; na segunda revisão cega o v7 recebeu 58,3 (só conteúdo e novidade) e eu havia previsto 57-58. Para uma nota independente é preciso rodar a revisão cega com revisores de contexto limpo (agentes), o que só faço se o Carlos pedir de forma explícita.

## 1. As contribuições, uma a uma

Escala de novidade de 1 a 5, como a das revisões cegas (média dos revisores no v7: protocolo 2-2,5; estrutura gulosa 2-2,5; "aprendizes ≈ aleatório" 2-3; armadilha da ordem 2,5-3).

| # | Contribuição | O que é novo | Evidência no v9 | Como um revisor cético a lê | Novidade (minha) |
|---|---|---|---|---|---|
| C1 | **Laboratório exatamente solúvel** (RLS_k em LeadingOnes): valores exatos de aleatório, ação, mistura, cronograma e oráculo dinâmico por distribuição progressiva, sem simulação | usar a cadeia exata para **validar o protocolo de auditoria** (ele recupera os valores exatos, sem maldição do vencedor) e como o regime em que a teoria diz que aprender deve pagar; as condições são manipuladas uma a uma | 10 células registradas + série de tamanhos até n = 1600 + deslocamento; previsões 10/17, 5/9, 1/4 | "problema de brinquedo com dois operadores"; a teoria de base já existe (Lissovoi et al.); falta um teorema | **3,5** |
| C2 | **A escada de competidores offline** (ação, mistura, cronograma) e a constatação de que o competidor certo de um aprendiz é o **cronograma validado**, não só a ação | a ação única pode ficar *abaixo* do aleatório (−2,5 pontos) porque o melhor operador muda na corrida; o cronograma captura 97-100% da folga; no DE a escada acrescenta +0,3 década | laboratório (exato) + DE (24 funções) + R‖Cmax (três fases perdem 0,17: maldição do vencedor) | "a estática ajustada como base já é padrão (Karafotias, Francesca, Yuan); o cronograma vem da literatura de configuração dinâmica" | **3** |
| C3 | **Estimandos e protocolo de auditoria** (captura, prêmio offline, regra estrita, equivalência, poder, divisão decisão/custo, teste de invariância à ordem) | a divisão decisão/custo e o teste de ordem com a cota de aprisionamento (explica 84%) são os mais específicos | 69 células de escalonamento/roteamento, ALNS de terceiros, ordem causal em 17 de 19 células | "componentes conhecidos, empacotados com cuidado" | **2-2,5** |
| C4 | **Três mecanismos medidos** (aprisionamento, depleção, crédito desalinhado) e o dilema informação-alinhamento | no laboratório o crédito proxy inverte o sinal de todos os aprendizes (causal); o modelo preditivo de depleção **falhou** o portão e está declarado | RQ3 + laboratório | "o mecanismo de crédito é razoável; o de depleção não foi validado" | **2,5-3** |
| C5 | **Evidência ampla**: seis hospedeiros, DE/BBOB com 14 aprendizes ajustados por função (e, se o Ciclo 59 concluir, jDE, JADE e SHADE) | réplica ampliada com ajuste por função e crédito alinhado | Entradas 289-293 | "réplica sólida, mas um resultado negativo em hospedeiros escolhidos pelos autores" | **2** (robustez alta) |
| C6 | **Pacote de reprodutibilidade** (biblioteca, hashes, 49 de 95 previsões registradas, auditorias de 207 + 568 números, 1.684 testes) | transparência do processo | repositório | valor de qualidade, não de novidade | n/a |

**O que o artigo pode afirmar com segurança:** num regime construído para o aprendizado pagar, ele paga contra aleatório e contra a melhor ação, mas não contra o cronograma validado offline; as condições (folga dinâmica, teto, crédito, estacionariedade, informação, deslocamento) agem como previsto; nos hospedeiros práticos testados nenhum aprendiz ajustado passa a escolha validada em média. **O que não deve afirmar:** "aprender nunca paga" (há 2 de 69 células, 9 funções do DE e a função 12); que a escada é completa; que a conclusão vale para outros operadores ou problemas além dos testados.

## 2. Nota estimada

| Critério (1-5) | v7 (média dos 4 revisores cegos) | v9 (minha estimativa) | Por quê |
|---|---|---|---|
| Relevância | 4,0 | 4 | tema central de EC; DE/BBOB e hiper-heurísticas |
| Originalidade | 2,25 | **3** (2,5-3,5) | laboratório exato + escada respondem ao pedido dos revisores (explicar e mostrar um regime em que aprender deve pagar); a tese em si não é nova |
| Solidez | 3,5 | **4** (3,5-4) | valores exatos, previsões registradas, auditoria numérica; ressalva: médias do DE carregadas pelas Rosenbrock |
| Avaliação | 3,5 | **4** | seis hospedeiros, aprendizes ajustados, laboratório com verdade conhecida |
| Significância | 2,5 | **3** (2,5-3) | regra de uso e condições são úteis; falta um caso prático em que aprender vença |
| **Nota global (0-100; 65 = weak accept)** | **58,3** | **≈ 63 (faixa 58-68)** | média das categorias de 3,15 para 3,6; ≈ 15 pontos por ponto de categoria, com desconto cético porque revisores humanos podem achar o laboratório "de brinquedo" |

Probabilidade de a nota independente ficar em 65 ou mais: ≈ 40%. Teto realista com o Ciclo 59 confirmando um caso prático e o texto polido: **68-70**. A meta de 85 continua fora de alcance para este desenho.

## 3. O que um revisor cético vai atacar (em ordem)

1. **Novidade e "brinquedo".** A tese é conhecida; o laboratório tem dois operadores e nenhum teorema. *Já feito:* o laboratório é apresentado como instrumento de validação do protocolo e como positivo controle, não como descoberta. *Falta:* uma proposição curta (a política míope é ótima para todo horizonte; hoje está só "verificado numericamente") ou um segundo laboratório (controle da taxa de mutação do (1+1) EA, clássico na teoria).
2. **Validade externa.** Hospedeiros de escalonamento dominam; o DE tem F e CR fixos e estratégias de um pool. *Em curso:* o Ciclo 59 (controle de parâmetros com jDE, JADE e SHADE).
3. **Estatística.** 24 funções como unidade, médias carregadas por poucas, registro interno (não público). *Já feito:* contagens e medianas ao lado das médias; limitações declaradas.
4. **Implementações.** "Q-Learning" é uma implementação; JADE e SHADE são reimplementações minhas. *Já feito:* testes das fórmulas, ressalva no texto.
5. **Densidade.** Muitos números em 8 páginas. *Falta:* uma passada de corte e ordenação depois que o Ciclo 59 entrar.
6. **Declaração de uso de IA.** Decisão do Carlos.

## 4. Próximos passos para subir a nota

- **Ciclo 59 (em curso, pré-registrado, Entrada 294):** controle de parâmetros em DE. Se SHADE passar a escada, a conta ganha um exemplo prático; se a folga dinâmica do ajuste prever onde a adaptação ganha (previsão N8), a conta ganha um teste fora da amostra; se nada ganhar, o resultado negativo passa a cobrir o estado da arte.
- Depois: passada de texto (cortes e ordem), decisão sobre o segundo laboratório e, se o Carlos quiser, a **revisão cega do v9** para ter a nota independente.

## 5. Atualização (30/11, noite): as vertentes para passar de 70

O Carlos pediu para achar as vertentes que tornam o trabalho mais forte de fato antes de qualquer revisão cega. O mapa, os três pilotos (um aprendiz com estrutura que supera o cronograma validado no laboratório; o potencial de aprendizado mensurável e nulo nos hospedeiros práticos; o reconhecimento de classe pela população inicial, que **não** funciona) e a literatura que muda o posicionamento (o laboratório é um caso do benchmark de DAC de Biedenkapp et al. 2022; a teoria de seleção online de Antipov e Doerr 2026) estão em [vertentes_para_romper_o_teto_2026-11-30.md](vertentes_para_romper_o_teto_2026-11-30.md). **Estimativa com as vertentes V1-V4 e a reestruturação: 70-74 (central 71), chance de passar de 70 ≈ 55%**; sem V1 e V2, 63-66.
