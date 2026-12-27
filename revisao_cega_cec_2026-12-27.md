# Décima revisão cega (v16), 2026-12-27

Pasta isolada `C:\cec2027_manuscript`, sessão separada, as mesmas instruções da nona (só mudou o número de páginas). Os quatro declaram que não viram notas ou versões anteriores. Relatórios em `revisao_cega_cec_2026-12-27_relatorios/`.

## Notas

| | Conteúdo | Geral | Teto | Clareza | Recomendação |
|---|---|---|---|---|---|
| R1 computação evolutiva | 64 | 57 | 77 | 2 | borderline |
| R2 metodologia | 66 | 60 | 79 | 2 | borderline |
| R3 pesquisa operacional | 61 | 56 | 76 | 2 | borderline |
| R4 bandits e controle bayesiano | 65 | 60 | 77 | 2 | borderline |
| **média** | **64.0** | **58.25** | **77.25** | **2** | |
| nona (v15) | 60.75 | 56.25 | 76.0 | 2 | |

Condições iguais às da nona, então a comparação é válida, mas são outros quatro sorteios de revisor: +3.25 e +2.0 cabem em boa parte na variação entre revisores. Aceitação: cerca de 65. O conteúdo está na borda; o geral é puxado para baixo pela densidade.

## Críticas conferidas

| Crítica | Quem | Veredito |
|---|---|---|
| O KG em bloco tem antecedente: KG(*), de Ryzhov, Frazier e Powell (2010), para bandits online | 4 de 4 | **Procede** (resumos conferidos, texto completo não). É falha de atribuição nossa: citar e deixar de apresentar como método novo |
| Falta o intervalo pareado aprendiz menos aleatório | 4 de 4 | **Procede, e muda o resultado:** 24 das 27 configurações são piores que o aleatório (intervalo individual de 90%), 19 com intervalos simultâneos, nenhuma é melhor. Melhor: -0.06 ± 0.17 (post hoc) |
| Tabela II: quem aprende melhor o efeito plantado vai pior na tarefa real | R2 | **Procede:** Spearman -0.71 nos sete (p = 0.07) e -0.54 em 21 configurações não independentes. Já estava na Entrada 322, sem ir ao texto |
| O teto de 8n do bloco estraga a regra em n grande | R1, R2 | **Procede só no limite.** No nível 0, o teto não muda nada até n = 6400; em n = 10^6, n·Pr(desistir) volta a subir (0.97 contra 0.21 sem teto). Trocar por C n ln n |
| RQ3 é identificação implícita, não memória explícita | R2, R4 | **Procede em boa parte:** só com o estado (diversidade, dispersão, estagnação) o ganho é 0.41 dos 0.53; o resto acrescenta 0.12 ± 0.08 (post hoc) |
| Duas das cinco camadas (0.48 e 0.39) ficam abaixo da margem de 0.5, e o texto não diz | 4 de 4 | **Procede** |
| "Does not shrink" sob deriva aparece no resumo como fato | 4 de 4 | **Procede:** é numérico, duas taxas, n = 100 a 400 |
| Histórico no DE: o primeiro terço só mostra uma estratégia, então a memória testada é passiva | R2, R3 | **Procede.** O "estado" também já resume o passado (estagnação, último sucesso) |
| Prova da Proposição 4: falta mostrar que a desistência é definitiva quando 2s ≥ 1 | R1, R4 | **Procede; conserto curto:** com a posteriori parada, o índice do RLS_2 não cresce com o nível nem com o tempo. Faltam também suporte finito e prior independente de n |
| Proposições 2(e) e 3: uma linha em cada | 4 de 4 | **Procede** (as trajetórias não se cruzam; a concentração é exponencial e Pr1(F) polinomial) |
| Limite inferior é do tipo Lai-Robbins; faltam Jansen e Zarges (orçamento fixo) e Edwards et al. | R1, R2, R4 | **Procede;** citações a conferir antes de incluir |
| "O aprendiz precisa valorizar informação pelo orçamento restante" não está demonstrado; Thompson não aparece na Fig. 1b | R4 | **Procede:** suavizar e pôr Thompson na figura |
| O resumo omite SHADE (+0.83) e a sonda (+0.59), que favorecem usar a execução | R3 | **Procede em parte:** SHADE empata com uma distribuição afinada, e a sonda usa modelo offline |
| Não há hospedeiro combinatório | R3 | **Procede,** mas é trabalho para a versão do periódico |
| V(t,i) não tem limite superior certificado | R3, R4 | **Procede;** já declarado como limitação |

## O que os quatro pedem em comum

1. **Teorema sob deriva:** a memória vale Θ(n) níveis quando a qualidade muda, contra O(log n) quando é fixa. É a primeira ou segunda prioridade teórica dos quatro. Já tentei uma vez e não fechei a parte da política (t, i) arbitrária.
2. **Atribuição ao KG(*).**
3. **Intervalos pareados no DE.**
4. **Cortar:** controle de parâmetros, RQ3, potencial em D = 10, modelo mal especificado.

## Plano proposto: última rodada antes do polimento

**A. Texto, sem execuções novas.** Atribuição ao KG(*) e a Lai-Robbins; intervalos pareados; resumo com as condições e o alcance certos; camada contra a margem; consertos das Proposições 2 a 4; RQ3 rebaixado a uma frase. Cortes: controle de parâmetros, RQ3, D = 10 e modelo mal especificado saem para a versão longa. O espaço vai para uma tabela e uma figura da deriva e para frases menos densas. Alvo: clareza 3.

**B. Teoria, com prazo.** (1) O ganho de juntar tempo e nível é Ω(n): esboço do R1, risco baixo. (2) Dicotomia sob deriva: risco médio; se não fechar, fica como evidência numérica. (3) Regra de blocos com teto C n ln n, ou uma regra de razão de verossimilhança, com prova O(log n).

**C. Uma bateria.** Repetir o teste de memória no DE com um primeiro terço que alterna as cinco estratégias, e um controle plantado registrado, com dose ajustada à distância entre as ações. Thompson até n = 1600 na Fig. 1b.

**Depois disso, congelar** o conteúdo e só polir. O segundo hospedeiro, o certificado de V(t,i), o RQ3 e o SHADE ficam para o Journal of Heuristics.
