# Resultados e contribuições (2026-12-01, depois da Fase 3)

Atualiza `resultados_e_contribuicoes_2026-11-30.md`. Estado: tudo registrado no diário (Entradas 286 a 298), **96 de 152 previsões registradas em dezesseis baterias**, 1.742 testes passando, auditoria numérica do v10 com 202 de 202 verificações. **Nada commitado depois de `afc9360`** (commit só quando o Carlos pedir).

## 1. A tese, depois da Fase 3

> **O potencial do aprendizado online é mensurável antes de construir o aprendiz. Onde existe, só um aprendiz com estrutura o realiza (e pode superar o melhor competidor offline); os aprendizes genéricos, inclusive o estado da arte, não. Nos hospedeiros práticos testados o potencial é, em geral, nulo. Quando o hospedeiro esconde um rótulo (a função, no DE), a estrutura pode ser aprendida offline, mas é um modelo da família conhecida.**

Duas correções à versão de 30/11: (1) a exploração **não é uma lei**: no laboratório o único operador informativo precisa ser jogado (o Bayes sem exploração é frágil), mas no DE a trajetória da própria estratégia padrão já revela a função, e a sonda aleatória só custa orçamento; (2) o ganho do aprendiz com estrutura aprendida vale para **funções conhecidas**: diante de uma função nunca vista a média é nula e há perdas de até 5,6 décadas.

## 2. Resultados

| # | Resultado | Evidência | Nível |
|---|---|---|---|
| R1-R9 | (como em 30/11) laboratório com qualidade oculta: aprendiz com estrutura passa o cronograma validado (+0,69 a +3,31 pontos; eficiência 0,25 a 0,89), robustez e fragilidade do Bayes sem exploração; proposição da política míope; SHADE em paridade com a distribuição estática validada; potencial nulo em 73 de 90 células práticas | Entradas 294-296 | registrado |
| R10 | **Estrutura aprendida offline realiza o potencial do rótulo no DE (família conhecida):** acurácia de classe 0,82, eficiência do Bayes **0,99** (MAP 1,00, kNN 0,98), contra **0,57** da regressão sem classe; ganho líquido +0,61 década (IC90 +0,20 a +1,13); realizado em 7 de 7 funções com potencial e fora da margem em 1 de 17 sem potencial; o potencial medido no ajuste prediz onde (Spearman 0,82) | Entrada 297 (instâncias 6-15), 11 de 14 previsões | registrado |
| R11 | **Confirmação em instâncias novas (16-25), com os mesmos modelos de classe:** a sonda que explora repete (eficiência 0,99), e a **sonda que só joga a estratégia agrupada** (sem custo) ganha **+1,27 década**, **+0,59 sobre a melhor estratégia sem rótulo** (p = 0,002; a frente em 13 funções, atrás em 2) e **empata com a estratégia validada que conhece o rótulo** (+0,01); eficiência 0,87; aprendiz fora da margem em 18 de 19 células (função × sonda) com potencial e em nenhuma de 29 sem | Entrada 298, 9 de 10 previsões (a hipótese da sonda fixa nasceu de uma análise pós hoc da Entrada 297, por isso a confirmação) | registrado |
| R12 | **Limites que o artigo precisa dizer:** (a) a sonda aleatória custa 0,29 a 0,43 década e deixa o ganho líquido sobre a melhor estratégia sem rótulo em só +0,18 (+0,26 nas instâncias novas, p = 0,17): no DE explorar não compensa; (b) o potencial é concentrado em poucas funções cuja identidade depende das instâncias (Bent Cigar e as duas Rosenbrock carregam 86% nas instâncias 6-15 e 32% nas 16-25: a previsão D9 falhou); (c) função nunca vista (leave-one-function-out): média +0,02, mas perdas de até 5,6 décadas (f5) e potencial perdido em f12 e f16 | Entradas 297 e 298 | registrado (a); registrado e pós hoc (b, c) |

## 3. Contribuições (o que o artigo pode afirmar) e a anterioridade

| # | Contribuição | Anterioridade e o que é novo | Força |
|---|---|---|---|
| C1 | Extensão do benchmark LeadingOnes de DAC (Biedenkapp et al. 2022) com **qualidade oculta por execução**, valores exatos, escada de competidores e teto bayesiano: o primeiro caso em que a inferência online é *necessária* | Biedenkapp: sem tipo oculto; Antipov e Doerr 2026: teoria da troca idealizada | média-alta |
| C2 | **Potencial, eficiência e regra de paridade do espaço de ações** como estimandos de auditoria, medidos antes do aprendiz, com o teste preditivo registrado (onde o aprendiz ganha) | Componentes conhecidos (oráculo, gap); Vermetten et al. 2019 quantificam o potencial de troca no CMA-ES; novo: decomposição, regra de paridade, teste fora da amostra | média |
| C3 | **Estrutura, não informação:** realiza até 89% do potencial no laboratório e 99% no DE (rótulo) contra 0,57 da regressão genérica; genéricos e SHADE não | A ideia é clássica (controle bayesiano; seleção por execução de Kostovska et al. 2022); novo é medi-la contra o teto exato e contra o competidor offline de mesmo espaço de ações, em instâncias novas | média-alta |
| C4 | Proposição de otimalidade míope (acoplamento) | Böttcher-Doerr-Neumann (tempo até o ótimo); novo: horizonte fixo, políticas com memória | baixa-média, rigorosa |
| C5 | Auditoria prática em DE e escalonamento/roteamento: nenhum aprendiz passa o competidor offline de mesmo espaço de ações | Replica Francesca 2011, Yuan 2014, Turkeš 2021 | baixa-média (robusta) |
| C6 | Resultados honestos de **limite** (exploração não é lei; família conhecida; potencial concentrado) e o pacote reprodutível (previsões e hashes antes de rodar, auditoria, testes) | — | n/a |

## 4. Limites que o artigo declara

1. Os aprendizes com estrutura do laboratório conhecem o processo e uma prévia: são um teto. No DE a estrutura é aprendida, mas das mesmas 24 funções.
2. O aprendiz da Fase 3 é seleção por execução da literatura (Kostovska et al. 2022) na forma mais simples; é instrumento de medida, não método novo.
3. O potencial prático é limite inferior proxy e **não limita** o ganho (N15); no DE é concentrado e instável entre instâncias.
4. O "melhor genérico" é otimista; as comparações com a estratégia agrupada e a validada são entre métodos rodados nas mesmas instâncias com sementes diferentes (unidade = a função).
5. JADE, SHADE e jDE são reimplementações; K = 100 da sonda fixa foi escolhido no ajuste, mas a hipótese da sonda fixa é pós hoc.

## 5. Estimativa de nota (minha, cética)

Com R1-R12 e a reestruturação: **≈ 72 (faixa 66-77)**, contra 70-73 antes da Fase 3 e 63 no v9. A chance de passar de 70 sobe para uns **60-65%**. A Fase 3 fecha a peça que eu apontava como a que faltava (uma célula prática com potencial grande realizada por estrutura), com réplica registrada em instâncias novas; o que limita é a anterioridade (a seleção por execução já existe), o potencial concentrado e o fato de valer só para família conhecida. **A única medida é a revisão cega independente**, que o Carlos preferiu adiar para depois do v10.

## 6. Onde mandar (decisão do Carlos)

- **CEC 2027:** 8 páginas incluindo referências, duplo-anônimo, submissão em 15/03/2027 e notificação ≈ 01/05/2027 (CFP oficial; confirmar). O v10 compila em 8 páginas (7,8 de texto).
- **Journal of Heuristics, edição especial "Metaheuristics for Shaping and Optimizing a Sustainable Future"** ([chamada](https://link.springer.com/collections/bfcddefagi)): prazo 18/04/2027, sem limite de páginas, escopo com "new experimental methodologies", "algorithm comparisons", "self-tuning", "algorithm portfolios" e aprendizado de máquina; as políticas do periódico casam com a auditoria (ajuste só no treino, controle de componentes, insight no lugar da corrida). O tema "sustentável" é só um vínculo frouxo. Exige trabalho inédito e **não sob avaliação em outro lugar**: não dá para o mesmo conteúdo ir ao CEC e à edição especial ao mesmo tempo. Template Springer Nature e citações autor-ano.
- **Minha recomendação:** CEC primeiro, com o v10; depois a versão estendida (escalonamento e ALNS completos, apêndices) ao *Journal of Heuristics* como submissão regular, depois de 01/05, o que dá duas publicações (conferir antes a regra de versão estendida). **Alternativa:** artigo completo só na edição especial.

## 7. Próximos passos

1. Decisão de destino; se for o periódico, o OK para baixar o template Springer Nature (nome, origem e tamanho serão informados antes).
2. Revisão cega independente do v10 (só se o Carlos pedir).
3. Commit e push do que foi feito depois de `afc9360` (v10, Entradas 297-298, auditoria, tabelas e figuras): só com o OK explícito do Carlos.
4. Pendências do Carlos: coautor, Zenodo, financiamento, redação da divulgação de IA (o periódico pede documentar o uso de LLM na seção de métodos), link anônimo.
