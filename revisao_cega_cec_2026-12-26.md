# Nona revisão cega (v15), 2026-12-26

Primeira rodada sem vazamento conhecido: pasta isolada `C:\cec2027_submission`, sessão separada, perguntas neutras. Os quatro revisores declaram que não viram notas ou versões anteriores. Relatórios em `revisao_cega_cec_2026-12-26_relatorios/`.

## Notas

| | Conteúdo | Geral | Teto | Recomendação |
|---|---|---|---|---|
| R1 computação evolutiva | 60 | 56 | 76 | borderline |
| R2 metodologia | 59 | 55 | 74 | borderline |
| R3 pesquisa operacional | 63 | 58 | 77 | borderline |
| R4 bandits e controle bayesiano | 61 | 56 | 77 | borderline |
| **média** | **60.75** | **56.25** | **76.0** | |

O limiar aproximado de aceitação na escala das instruções é 65. Rodadas anteriores (média 57.5 / 50.5 / 69.5 na oitava, weak reject) tiveram vazamento e outras perguntas: a diferença não mede só o texto. Clareza 2 de 5 nos quatro.

## Erro nosso, confirmado depois da revisão: B* não é exato

R1, R3 e R4 perguntaram como B* pode ser "exato" com crença contínua. Não é. `pmsp/lo_bamdp.py` usa uma grade de crença (G=30) com interpolação linear. O valor é convexo na crença, então a interpolação superestima B* e infla a camada de memória.

| célula | B* G=30 | G=60 | G=120 | KG (Entrada 321) | camada G=30 | G=60 | G=120 |
|---|---|---|---|---|---|---|---|
| X10 (n=100, c=0.10) | 40.374 | 40.300 | 40.261 | 40.197 ± 0.030 | 0.610 | 0.536 | 0.497 |
| X40 (n=100, c=0.40) | 89.633 | 89.544 | não terminou | 89.461 ± 0.037 | 0.963 | 0.874 | -- |

- A captura do KG está **subestimada**, e a "queda com n" (0.82, 0.65, 0.19) pode ser artefato: o viés tende a crescer com o número de passos.
- Em n=400 o que está garantido é só a faixa entre o KG simulado (90.75 ± 0.06) e o valor da grade (91.18). A camada fica entre cerca de 0.10 e 0.53 ponto.
- O diário (Entrada 300) já registrava o erro da grade em n=100, e outro registro anota que a política de B* simulada fica 0.43 abaixo em n=400. O aviso não chegou ao artigo. A auditoria confere texto contra arquivo, não o método, e por isso não pegou.
- **Usam a mesma discretização e precisam ser refeitos ou limitados:** a camada de memória das Entradas 300, 304, 305, 311 (deriva), 312, 318 e 321, e provavelmente 308 e 309. O crescimento da camada com a deriva (2.22 para 2.45, 1.50 para 2.09) não pode ser afirmado até a conferência.
- **Não dependem da grade:** V(t), V(i), V(t,i), O, a prova O(log n), a Entrada 319, os aprendizes simulados e tudo do DE.

## Críticas conferidas contra os dados

| Crítica | Quem | Veredito |
|---|---|---|
| "Tudo é identificação implícita" (1.2 a 5.5) é falso: o cronograma não observa nada e já ganha 2.3 a 3.3 de V(i) | 4 de 4 | **Procede.** O defensável é V(t,i) − max(V(t),V(i)) = 1.2 a 2.5 |
| "A memória some" depende da unidade: em níveis a camada cresce | 4 de 4 | **Procede** com os B* atuais (0.96, 1.57, 2.14 níveis); os valores mudam com B* corrigido |
| "Execução curta" contradiz a Tabela I: em n=100 a camada é menor em c=0.10 | R1, R2 | **Procede** |
| O resumo cita +0.39 sem o +0.09 ± 0.18 fora da amostra | 4 de 4 | **Procede** |
| A escolha aleatória (−0.09) tem média melhor que os 27 aprendizes, e isso não está dito com clareza | R1, R3 | **Procede** |
| DE: −0.14 ± 0.48 é inconclusivo, não derrota | 4 de 4 | **Procede** |
| O DE não mede a camada de memória | 4 de 4 | **Procede** |
| SHADE: "diversidade, não adaptação" contradiz a própria tabela (aleatório contínuo: −0.20) | R2 | **Procede** |
| 0.99 para 0.60 contra 0.96 para 0.53 | R1, R2, R3 | **Procede:** grade de tempo de 50 blocos contra até 200 |
| "Só um aprendiz que valoriza informação": um só foi testado | R3, R4 | **Procede** |
| Proposição 2(d): Freedman exige incrementos limitados | 4 de 4 | **Procede.** Trocar por Bernstein para caudas geométricas; conclusão não muda |
| Proposição 1: o acoplamento do esboço está mal escrito | 4 de 4 | **Procede.** Enunciado correto; acoplar por contagem de melhoras |
| Turkeš et al. relata efeito positivo pequeno da adaptação | R3 | A conferir na fonte antes de corrigir |
| KG tem perda linear em n: abandona o RLS_2 cedo com probabilidade fixa | R4 | **Plausível.** O − KG em níveis: 1.27, 1.89, 3.11, 4.84 para n=100 a 800. A testar |

## Plano proposto

**E. Conserto de B* (primeiro, bloqueia o resto).** Resolvedor com erro controlado: limite superior pela grade refinada e limite inferior pela simulação da política com crença exata. Refazer a camada nas células principais e na deriva. Critério: largura do intervalo menor que 0.1 ponto, ou reportar o intervalo.

**A. Correções de texto.** Decomposição corrigida (cronograma, estado, interação, com V(∅)); memória em níveis e em fração de n; resumo com o valor fora da amostra; "inconclusivo" no DE; SHADE; provas; literatura que falta (Singh et al. 1994, Littman 1994, Frazier e Powell 2010, Ghosh et al. 2021, Cohen e Parmentier). Cortar a Tabela III, escalonamento e roteamento e as contagens de previsões.

**B. Aprendizes do laboratório.** KG em bloco (valoriza m tentativas seguidas), gradiente aleatório generalizado (GRG), e KG, míope e bloco até n=1600, para testar a perda linear.

**C. Teoria.** Limite inferior Ω(log n) para O − B*, que daria Θ(log n); e, sob deriva, camada Ω(n). Juntos formam a dicotomia pedida pelos quatro.

**D. DE.** Efeito plantado que muda com a fase da busca e doses graduadas; depois, estimar a camada de memória em algumas funções com muito mais execuções de afinação.

Ordem: E, A, B, C, D. As partes B, C e D serão pré-registradas.
