# Sétima revisão cega do CEC (v14) — síntese e plano (2026-12-23)

Registros em `revisao_cega_cec_2026-12-23_relatorios/` (instruções e README com as notas e os pontos).

## Resultado

| | conteúdo | geral | teto |
|---|---|---|---|
| esta rodada (média dos 4) | **57.0** | **50.25** | **68** |
| rodada 6 | 57.75 | 51.25 | 68.5 |

Os quatro revisores mantêm o teto em 67–69.

As Entradas 310–314 (lei do sumiço, deriva, aprendizes sob deriva, DE em D = 20) não moveram a nota. Os revisores as leem como:
- esperadas da teoria: certeza-equivalência, bandits não estacionários, KG de horizonte finito;
- confundidas com o desenho dos aprendizes, no caso do DE.

## Leitura (minha, como revisor cético)

O artigo bateu num platô de ~57/50 há quatro rodadas. Os pedidos agora convergem para três coisas:

1. **O teste justo no DE em D = 20.** Um aprendiz online que veja o tempo/estado e use crédito alinhado. Sem isso, "nenhum aprendiz chega ao cronograma" é sobre ESTES aprendizes. É barato, porque a infraestrutura das Entradas 313–314 existe. Se o aprendiz contextual chegar ao cronograma, a tese da escada sai reforçada: o que importa é a realimentação de estado/tempo.
2. **Conteúdo formal quantitativo:** a taxa da camada (n^-1/2) com prova, e uma lei para a deriva. Esse é o pedido que pode mover o "esperado da teoria" para "derivado e quantificado".
3. **Limpeza do texto:**
   - recolocar o certificado do (t,i), cortado por espaço no v14, que três revisores pediram;
   - suavizar "every rung exact", "no learner reaches it" e "KG captures mostly";
   - marcar o post hoc;
   - tirar a contagem de previsões do papel de evidência;
   - reduzir a densidade.

## Plano proposto (camadas A → B → C)

**A. Texto, ~1 dia.**
- A1: recolocar o certificado da Entrada 306 e trocar "every rung is computed exactly" por "every rung but the (t,i) policy, certified by restarts and exhaustive search on small cells, is exact".
- A2: "none of the seven learners tested" no lugar de "no online learner".
- A3: KG "for n ≤ 200 with the right form".
- A4: marcar no resumo o que é post hoc.
- A5: contagem de previsões só nas Limitações, como registro.
- A6: reduzir a densidade do resumo.

**B. Reanálise, barata.**
- B1: deriva natural no DE D = 20. Com as bifurcações da Entrada 313: a melhor continuação muda entre segmentos e entre execuções da mesma função? A troca do melhor operador dentro da execução é medida, não injetada.
- B2: intervalo da eficiência por reamostragem conjunta (razão), conferir.

**C. Evidência nova** (pré-registrada, 2 workers):
- C1 (Entrada 315): aprendizes contextuais no DE D = 20.
  - Tempo (segmento) × estado grosso × estratégia: ε-guloso, Thompson e Q-learning contextual.
  - Crédito alinhado (log da melhora do incumbente) e crédito de taxa de sucesso.
  - Ablação com crédito-oráculo (o efeito marginal da ação por bifurcação, num subconjunto).
  - Contra a estratégia validada, o cronograma validado e os aprendizes da Entrada 314.
  - Estimativa: 1 a 2 dias, a maior parte de computação.
- C2: o KG sobre o modelo EM de segmentos ajustado na afinação, no DE D = 20 (pedido de R2 e R4). Mais arriscado; depois do C1.
- C3: formal. Proposição de taxa (limite superior O(n^-1/2) com constante explícita, a partir da prova da sonda) e uma proposição de deriva (limite inferior da camada sob troca markoviana). Trabalho meu, de texto e verificação numérica.

O limite de 8 páginas exige cortar para cada acréscimo. Os revisores sugerem cortar os hospedeiros de escalonamento/ALNS (uma frase), a tabela de controle de parâmetros e a maior parte da sonda com rótulo oculto. Essa decisão de recorte muda o escopo do artigo, então é do Carlos.
