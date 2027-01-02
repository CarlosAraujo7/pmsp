# Revisão interna do v17 por quatro agentes (2027-01-01)

Não é revisão cega: os agentes foram abertos neste projeto e recebem as anotações dele. Por isso não deram nota. Leram só o PDF anônimo (commit 8b468aa). **Situação: os grupos A e B foram corrigidos no v17 no mesmo dia (ver o diário); C e D esperam os relatórios externos.** A lista será unida aos relatórios externos (`C:\cec2027_revisao_v17\reports`).

## A. Erros e afirmações a corrigir (só texto ou dado já existente)

| # | Problema | Conferência | Correção |
|---|---|---|---|
| A1 | Thompson em n = 400: 90.29 na Tabela I e na Fig. 1a, 90.59 na Fig. 1b | Confirmado: a tabela usa a Entrada 300 (4 mil execuções, ±0.28), a figura a 329 (±0.04). Compatíveis | Usar a 329 nos dois |
| A2 | "The exact value of the policy in the proof of Proposition 2" | Confirmado: o código lê a qualidade mais provável, a prova a trajetória mais próxima. O limite vale; a descrição não | Descrever a regra usada |
| A3 | O crescimento "steady" com C = 4 não mostra o logaritmo, pois C é menor do que a prova pede | Os incrementos 0.63 a 0.77 conferem; o argumento assintótico do agente não foi refeito aqui | Dizer que é o observado até n = 3200 |
| A4 | Prop. 7(ii) apresentada como efeito da deriva, mas tabela de tamanho fixo também perde Ω(n) com q fixo | Argumento lido, parece correto; falta escrever a prova | Reformular pela dependência em K, ou tirar o contraste |
| A5 | Resumo omite condições: deriva também pede "either operator may be better"; "learners that value one observation" é provado só para KG e Bayes-míope | Confirmado no texto | Completar |
| A6 | "the bound fails" com q em sentidos opostos: só a prova falha | Confirmado: a nota de provas diz só que o argumento falha | "the proof fails" |
| A7 | "cannot be told from the optimum up to n = 400": captura de 0.93 ± 0.05 em (100, 0.4) exclui 1 | Confirmado | "within 0.05 points of the optimum" |
| A8 | DE: nenhuma política que desconhece a função é melhor que a aleatória; o texto não diz | Confirmado na Tabela III; nem a estratégia por função (+0.32 ± 0.51) | Dizer no texto e no resumo |
| A9 | Resumo omite configuração padrão, comparação post hoc e pouco espaço para ganho no teste de memória | Confirmado | Completar |
| A10 | Falta dizer o piso de erro de DE (1e-8) e as constantes dos aprendizes | Confirmado | Parágrafo curto de configuração |
| A11 | Custo de explorar: sem a f7 a média é de cerca de -0.07 | Confirmado | Suavizar "Nor is trying free" |
| A12 | Medianas e Wilcoxon de DE (negativas nas 27; p < 0.1 em 26) não estão no artigo | Já calculado | Incluir uma frase |
| A13 | O texto dá 0.05 para a desistência do KG com q = 1, mas isso conta só a sequência inicial de falhas | Simulação rápida, c = 0.4: total de 0.16 (n = 100) e 0.13 (n = 200) para o KG; 0.40 e 0.38 para o Bayes-míope (8 mil execuções; n = 400 não terminou) | Dar a probabilidade total, com uma simulação maior |

## B. Trabalhos relacionados que faltam

- Oliveto, Wang, Wu e Xu, PPSN 2026 (arXiv:2607.22036): hiper-heurística com aprendizado por reforço escolhendo entre buscas locais no LeadingOnes. Existe (conferido no arXiv). O mais próximo do nosso laboratório.
- Fialho, Gong e Cai, GECCO 2010 (10.1145/1830761.1830769, p. 1527-1534): seleção aprendida contra uniforme em DE no BBOB. Existe (Crossref). É a mesma pergunta da RQ2; precisa ser lido, pode contradizer o nosso resultado.
- Alanazi e Lehre, EvoCOP 2016 (Crossref); Doerr, Oliveto e Warwicker, 2026 (arXiv:2605.29916); Sharma et al., 2020 (arXiv:2005.05613).
- Bandits: Panaganti e Kalathil 2020, Garivier e Moulines 2008 (arXiv conferidos); Kaufmann et al. 2012, Mersereau et al. 2009 (não conferidos aqui).
- Reler as citações [13] e [56]; trocar ou completar [56] por Doerr 2019 (arXiv:1801.04487).

## C. Apresentação

1. Quadro único da teoria (condição, perda de cada política), no lugar de parte do texto; provas longas na nota `cec/proofs_v17.pdf`.
2. Renomear o oráculo (O colide com a notação assintótica); reduzir o vocabulário.
3. Resumo de até 220 palavras e contribuições em 4 a 6 linhas.
4. Fig. 1 com letras maiores; trocar o painel (c).
5. DE: começar pela pergunta da memória; encurtar o primeiro teste e o controle que falhou.

## D. Trabalho novo, opcional

1. Reanálise: teste de memória com o estado sem estagnação nem taxa de sucesso (dados já existem).
2. Prova: com q fixo, uma tabela de O(log n) células basta. Com A4, daria o contraste correto.
3. Experimento pequeno: a hiper-heurística do PPSN 2026 no laboratório.
4. Experimento médio: em DE, escolher a estratégia por indivíduo para dois aprendizes, contra a escolha uniforme por indivíduo. Pode mudar a manchete.
