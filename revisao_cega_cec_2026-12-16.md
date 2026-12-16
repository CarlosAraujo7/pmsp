# Quarta revisão cega do artigo do CEC (v11): síntese, conferência e plano

Data: 16/12/2026. Material: `cec/cec2027_v11_anon.pdf` (v11 com a Entrada 302, 8 páginas, md5 1ce9a68f05530fd4b34641aa054aca9a, fonte no commit `da252ad`), entregue sozinho, com as instruções, numa pasta isolada (`C:\cec_review_r4`). Pedido do Carlos: "Sim, pode rodar a quarta revisão cega" (10/12/2026). Relatórios brutos e instruções em `revisao_cega_cec_2026-12-16_relatorios/`.

**Incidentes:** (1) os quatro revisores pararam por limite de uso logo depois de ler as instruções; (2) na retomada, a pasta `C:\cec_review_r4` tinha sumido do disco (junto com a área temporária da sessão). Os quatro se recusaram a dar notas sem ler o PDF. A pasta foi recriada com o MESMO PDF (md5 conferido) e as instruções da rodada 3 com a seção F renovada; as instruções agora estão guardadas no repositório. Nenhum revisor usou busca na web (cada um fez 2 a 3 leituras); as citações deles são de memória e não foram verificadas.

## 1. Notas

| revisor (lente) | conteúdo | geral | teto | recomendação |
|---|---|---|---|---|
| 1 computação evolutiva e hiper-heurísticas | 58 | 51 | 69 | weak reject |
| 2 metodologia e estatística | 60 | 55 | 71 | borderline |
| 3 escalonamento e pesquisa operacional | 57 | 52 | 69 | weak reject |
| 4 bandidos e aprendizado por reforço | 61 | 55 | 73 | borderline |
| **média** | **59,0** | **53,3** | **70,5** | 2 weak reject, 2 borderline |

Rodada 3 (v10): 55,0 conteúdo, 50,8 geral, teto 67. **Ganho: +4,0 no conteúdo, +2,5 no geral, +3,5 no teto.** Clareza continua 2/5 nos quatro; originalidade 3/5 nos quatro.

## 2. Consenso (o que os quatro dizem) e conferência

| # | crítica | quem | conferência | veredito |
|---|---|---|---|---|
| K1 | A frase "um aprendiz online com tabelas aprendidas perde quase todo o ganho" não está identificada: o `ratio_ts` usa uma prior PLANA log-uniforme em [0,1; 10] (41 pontos, `pmsp/lo_ctx.py:ratio_grid`), enquanto a política offline da Entrada 302 usa a prior dos quintis ajustados. A diferença de 1,0-1,4 pode ser da prior/grade, não de "aprender online". Controles pedidos: Thompson/Bayes com a MESMA prior ajustada (R1 M2) e o B* sob o modelo ajustado, avaliado exatamente (R4 M1) | 4/4 | **procede** (conferido no código) | corrigir o texto já; experimento decisivo e barato |
| K2 | "Pequeno" é propriedade do desenho (q só multiplica o RLS_2, três valores, o operador ótimo não muda com q). Pedem uma varredura em que q mude QUAL operador é ótimo (espalhamento de q, q nos dois operadores, terceiro operador, q não estacionário) e uma caracterização formal | 4/4 | **procede**. Conferi: a camada do histórico é 18-30% do potencial total (0,60-1,18 de 2,94-4,64 pontos), não desprezível | experimento central para a próxima versão |
| K3 | O limite superior em DE (máximo de 25 resultados ruidosos) é otimista, e o "zero em 13 de 24" é efeito de piso (1e-8 a D = 10, 10^5 avaliações) | 4/4 | **procede** (o texto já diz que inclui ruído, mas o resumo convida à leitura errada) | texto já; debiasing e D = 20 depois |
| K4 | As contagens de previsões ("11 de 12", "4 de 4") não pesam como confirmação: registro interno, baterias sequenciais, previsões de alta probabilidade a priori | 4/4 | **procede em parte** (os hashes e o commit antes de rodar são verificáveis, mas não é um registro independente) | tirar as contagens do resumo; marcar o que é registrado e o que é post hoc |
| K5 | A política (t, i) é um limite inferior por subida de gradiente em 50 blocos; reportar a folga (refinar para 100-200 blocos) | R2, R4 | **procede** | checagem barata |
| K6 | Referências internas ("Entry 297/298") vazaram para as legendas | R1, R2, R3, R4 | **procede**: `cec/tab_probe.tex` e `cec/tab_potential.tex` | corrigir já |
| K7 | A tese é quase tautológica: com prior e modelo conhecidos o B* é projetável offline; é preciso definir o que é "aprendizado online" (aprender quando modelo ou prior são desconhecidos) e nomear os conceitos clássicos (EVPI, valor da memória, BAMDP, HiP-MDP) | R1, R4 (R2 em parte) | **procede**; é texto e uma proposição curta | texto + uma proposição |
| K8 | Faltam aprendizes fortes: knowledge gradient, IDS, BAMCP, meta-RL recorrente (R4); L-SHADE/jSO em DE (R3); reprodução de um ganho publicado de AOS-DE (R1) | R1, R3, R4 | procede como pedido; custo médio a alto | KG/IDS no laboratório é viável; o resto para a SI |
| K9 | Rótulo oculto no DE: treino e teste nas mesmas 24 funções; o potencial concentra-se em 3 funções; falta teste fora da suíte | 4/4 | já reconhecido no texto | SI |

Pontos fortes que os quatro reconhecem: laboratório exato e pareado; o controle SHADE contra a distribuição estática validada; a honestidade com resultados negativos (Fisher p = 0,69, perda LOFO, previsão que falhou); a versão por dados da (t, i) (Entrada 302) "responde à objeção óbvia" (R1).

Leituras erradas: R2 diz que "não realizado" vale só para os genéricos; o texto diz que os aprendizes com estrutura capturam no máximo 0,23 da camada do histórico (correto). R3 lê a eficiência 0,46-0,71 do Thompson contra o B* como "realização parcial": é eficiência sobre o cronograma, quase toda vinda da realimentação de estado. Nenhuma das duas muda o plano.

## 3. Plano

**Camada A (texto, agora, sem rodar nada):**
- A1. Tirar as referências ao diário das legendas (`tab_probe.tex`, `tab_potential.tex`).
- A2. Reescrever a frase do `ratio_ts`: "um aprendiz online com prior plana sobre o fator perde; a política offline com a prior ajustada mantém o ganho; separar prior e momento do aprendizado fica para C1". Até C1 rodar, não afirmar que a perda está em "aprender online".
- A3. Resumo: tirar as contagens de previsões; "zero em 13 de 24 (no piso de erro)"; "pequeno" → "18 a 30% do potencial total".
- A4. Definir "aprendizado online" (aprender sem o modelo ou a prior) e nomear EVPI / valor da memória / BAMDP, com citações VERIFICADAS na web antes de entrar.

**Camada B (reanálise barata):**
- B1. Refinar a (t, i) para 100 e 200 blocos nas cinco células e reportar a folga.

**Camada C (evidência nova, com pré-registro):**
- C1. (Entrada 303, consenso 4/4.) Com os MESMOS dados de afinação: (a) Thompson e Bayes-míope online com a prior ajustada (quintis) em vez da plana; (b) o B* sob o modelo ajustado (3 átomos, para caber na DP exata existente), avaliado exatamente sob o verdadeiro. Responde se a perda é da prior ou de aprender online. Custo: 1-2 dias.
- C2. (Entrada 304, consenso 4/4.) Varredura de informatividade: espalhamento de q ({0,1; 1; 10}), q que move o ponto de troca (o operador ótimo depende de q em mais níveis), opcionalmente um terceiro operador. Mostrar quando a camada do histórico é grande, com uma proposição: se o operador ótimo não depende de q em nenhum nível, o valor da memória é zero. Custo: cerca de 1 semana.
- C3. Aprendizes conscientes do horizonte no laboratório (knowledge gradient, IDS). Custo: 4-6 dias.
- C4. DE a D = 20 com orçamento sem piso, e limite superior com debiasing. Mais caro; candidato para a versão da edição especial.

**Camada D (do Carlos):** nada novo; as pendências de antes seguem (texto de uso de IA, coautor, Zenodo, financiamento, e-mail aos editores convidados, download do template).

**Ordem recomendada:** A + B1 → C1 → C2 → v12 → (C3, C4 para a edição especial). A1-A4 e C1 cabem antes de 28/02/2027; C2 também, se começar em dezembro.

**Expectativa calibrada:** os tetos dos revisores ficam em 69-73. Com A + C1 + C2 bem feitos, um conteúdo de 63-66 é plausível; a nota geral continua presa à densidade (clareza 2/5), que só melhora cortando hospedeiros práticos do texto principal.
