# Oitava revisão cega do artigo do CEC (v14, 2026-12-25)

- **PDF revisado:** v14 anônimo em 3477b32, md5 49c940dccdf1e54f7372429310211296, 8 páginas.
- **Relatórios completos:** `revisao_cega_cec_2026-12-25_relatorios/`.

## Ressalva de método: a revisão não foi totalmente cega

Os quatro revisores receberam no contexto o índice de memória do projeto, com as notas e os resumos das rodadas anteriores. O R4 avisou por conta própria, e a conferência dos registros confirmou os quatro casos.

- **Alcance:** o índice com notas anteriores também estava no contexto dos revisores das rodadas 4, 5, 6 e 7. Na rodada 3 o índice estava presente, mas a busca não achou notas de revisão nele.
- **O que os registros mostram:** nesta rodada, os revisores abriram só os dois arquivos permitidos e fizeram buscas na web.
- **Consequência:** as notas podem estar ancoradas. O "platô" de 57 a 58 pontos não pode ser lido como medida independente. As críticas valem pelo argumento, que pode ser conferido no texto.
- **Correção para a próxima rodada:** rodar os revisores fora deste projeto, numa sessão aberta na pasta isolada, sem a memória.

## Notas

| Revisor | Perfil | Conteúdo | Geral | Teto | Recomendação |
|---|---|---|---|---|---|
| R1 | EC / hiper-heurísticas | 58 | 52 | 70 | weak reject |
| R2 | metodologia / estatística | 58 | 50 | 69 | weak reject |
| R3 | OR / escalonamento | 57 | 50 | 69 | weak reject |
| R4 | bandits / RL | 57 | 50 | 70 | weak reject |
| **média** | | **57.5** | **50.5** | **69.5** | |

Rodada 7: 57.0 / 50.25 / 68.0. A diferença é menor que a variação entre revisores. Clareza: 2 de 5 nos quatro.

## Críticas em comum

1. **"A política (t,i) não aprende" está errado como interpretação (R3 e R4).**
   - Com q conhecido, a nossa proposição diz que o ótimo depende só do nível i.
   - Logo, o ganho de acrescentar o tempo vem de identificar q pela execução. A nossa própria prova diz "reading q off (t,i)".
   - B* − (t,i) é o valor da MEMÓRIA além de (tempo, nível), não o valor de "aprender".
   - Pedido: um degrau só de nível, π(i).
2. **O resumo omite o nulo de ruído em D=10 (4 de 4).** Ele diz "above the margin in 10", mas o corpo diz que o nulo é tão grande quanto o limite nas 10.
3. **O KG piora com n (4 de 4).** As capturas em c=0.4 são 0.89, 0.63 e −0.22. "Tie" suaviza. A regra multiplica o ganho de um passo por todo o orçamento restante, e isso leva a testar demais.
4. **A taxa O(n^−1/2+ε) parece folgada (R1 e R4, de forma independente).**
   - O − S em níveis: 2.08, 2.98 e 3.76. Sugere O(log n) níveis.
   - Candidata: O(log n / n), com sonda de C·n·log n passos e um limite de Chernoff uniforme no tempo.
   - São só três tamanhos, e a prova não foi feita.
5. **O limite em n=1600 não mostra queda (R1, R2, R3).** Em c=0.4 é 0.59, igual ao valor exato em n=400.
6. **D=20: assimetria de informação (4 de 4).** A estratégia e o cronograma são escolhidos por função e conhecem o rótulo; os aprendizes, não. Faltam o cronograma agregado (um só para as 24 funções) e aprendizes com início a quente.
7. **D=20: falta um controle positivo (R1, R2, R4).** Os aprendizes ficam abaixo da escolha aleatória (−0.32), então "nenhum dos 27" fala destes aprendizes, não do aprendizado online.
8. **"Temporal, not in-run information" é forte demais (4 de 4, com ênfases diferentes).** Apoia-se em dois modelos ajustados em poucas execuções.
9. **O degrau (t,i) usa 50 blocos de tempo e B* usa todos os passos (R2, R4; R1 e R3 citam).** A parte da camada que vem da discretização não é medida.
10. **O diagnóstico não tem comparação com preditores triviais, como a dispersão de q (R2, R3, R4).**
11. **Retirar a contagem de previsões (4 de 4).**
12. **Trabalhos não citados, a conferir antes de citar:**
    - arXiv 2507.08368, controle em LeadingOnes com mais informação de estado (R3 e R4);
    - Latent Bandits Revisited, arXiv 2006.08714 (R2 e R4);
    - To Switch or not to Switch, arXiv 2302.09075 (R3).

## Avaliação

- As críticas 1, 2, 3, 5 e 6 procedem: conferidas no texto do v14 ou nos números da Tabela I citados pelos revisores.
- A crítica 1 é a mais séria, porque atinge a tese central. É também a melhor oportunidade: recentrar em "quando um seletor de operadores precisa de memória?".
- A crítica 4 é promissora, mas ainda é uma conjectura.

## Plano proposto (aguarda Carlos)

**A. Correções de texto, sem experimento novo**
- Nulo de ruído no resumo.
- Tendência do KG em vez de "tie".
- "Persists" em vez de "grows" na deriva.
- Ressalva do rótulo e de "estes aprendizes" em D=20.
- Limite em n=1600 descrito como não informativo sobre a queda.
- Retirar a contagem de previsões.
- Conferir e citar os trabalhos do item 12.

**B. Degrau de memória (o maior ganho por esforço)**
- E318: π(i) exato em todas as células, com o controle de q conhecido, em que V(t,i) − V(i) deve ser zero.
- E319: refinar os blocos de tempo (50, 100, 200) para medir a parte da camada que é discretização.
- Reescrever a tese como memória implícita (t,i) contra memória explícita (histórico).

**C. Lei e método**
- Taxa O(log n / n): conferir numericamente em n=800 e 1600, depois tentar a prova.
- KG com horizonte corrigido, congelado antes de testar em n ≥ 400.

**D. DE em D=20**
- E320: comparadores que não conhecem a função (estratégia e cronograma agregados), por reanálise.
- E321: controle positivo com efeito plantado. É a única bateria pesada do plano.

**Ordem sugerida:** A → B → E320 → C → E321. Depois, a nona revisão, fora do projeto.
