# Sétima revisão cega (v14 anônimo, 2026-12-23)

- PDF revisado: `C:\cec_review_r7\submission_cec2027.pdf` (v14 anônimo em c278d27, md5 fc57dc1abd10957dbfbf2ee5bd1b5df4, 8 pp).
- Instruções: as da rodada 6, com Q3 e Q5 atualizadas (`INSTRUCOES_dos_revisores.md`).
- Revisores: 4 agentes de contexto limpo, que leram só os dois arquivos.

## Notas

| Revisor | Perfil | Conteúdo | Geral | Teto | Recomendação |
|---|---|---|---|---|---|
| R1 | EC / hiper-heurísticas | 58 | 52 | 69 | borderline |
| R2 | metodologia / estatística | 57 | 50 | 68 | weak reject |
| R3 | OR / escalonamento | 56 | 49 | 67 | weak reject |
| R4 | bandits / RL | 57 | 50 | 68 | weak reject |
| **média** | | **57.0** | **50.25** | **68.0** | |

Comparação com as rodadas anteriores:
- rodada 6 (v13): 57.75 / 51.25, teto 68.5;
- rodada 5 (v12): 58.5 / 52.3.

As notas estão estáveis, com leve queda.

## Linhas SCORES

- R1: content_novelty=58; overall=52; relevance=5; originality=3; soundness=3; evaluation=3; significance=3; clarity=2; ceiling=69; recommendation=borderline; confidence=4
- R2: content_novelty=57; overall=50; relevance=4; originality=3; soundness=3; evaluation=3; significance=3; clarity=2; ceiling=68; recommendation=weak reject; confidence=4
- R3: content_novelty=56; overall=49; relevance=4; originality=3; soundness=3; evaluation=3; significance=2; clarity=2; ceiling=67; recommendation=weak reject; confidence=4
- R4: content_novelty=57; overall=50; relevance=4; originality=3; soundness=3; evaluation=3; significance=2; clarity=2; ceiling=68; recommendation=weak reject; confidence=4

## Pontos em comum (4 de 4, salvo indicação)

1. **O resultado negativo do DE em D = 20 confunde aprendizado online com estes aprendizes.**
   - O crédito é a taxa de sucesso, que o próprio artigo mostra desalinhada.
   - Os aprendizes não veem o tempo nem o estado, enquanto o cronograma usa o tempo.
   - Pedido: um aprendiz contextual (tempo/segmento × estado), com crédito alinhado (log da melhora do incumbente), e/ou KG sobre um modelo EM ajustado na afinação. Também uma ablação com crédito-oráculo pelas bifurcações. Suavizar "no online learner reaches it".
2. **A lei de escala com prova completa:** taxa n^-1/2 com limites superior e inferior, e uma lei para a deriva (R1, R2, R3 e R4, F1/F2).
3. **A contagem de previsões não é evidência.** Separar no resumo o registrado do post hoc (4/4).
4. **A camada só-online é pequena e, sob q fixo, some.** A deriva foi injetada por construção: medir se há deriva NATURAL num hospedeiro prático, por exemplo cruzamentos das curvas de sucesso no DE (R1, R2, R3 E2).
5. **O degrau (t,i) é um limite inferior:** pedem certificado ou limite superior (R2, R3 e R4).
   - A Entrada 306 já certificou (novos inícios acrescentam ≤ 0.005; busca por vértices e aleatória concordam em 12 células pequenas). Esse texto foi CORTADO por espaço no v14 (cortes da Entrada 311).
   - Recolocar e suavizar "every rung is computed exactly".
6. **Densidade e clareza:** 2/5 em todos.
7. **A sonda com rótulo oculto é seleção por execução conhecida.** Cortar ou reduzir, e acrescentar uma opção de rejeição (R3 M4).
8. **Novidade.** O ladder é boa prática organizada; o delta é a paridade de ações e o degrau offline com realimentação de estado. As proposições e a deriva são esperadas da teoria (bandits não estacionários, certeza-equivalência). O mais original é a bifurcação com números aleatórios comuns mais o nulo de ruído.
