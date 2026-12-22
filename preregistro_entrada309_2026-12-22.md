# Pré-registro da Entrada 309 (2026-12-22): diagnóstico pré-execução da camada do histórico

Camada B3 do plano da sexta revisão cega (`revisao_cega_cec_2026-12-22.md`), aprovado pelo Carlos ("Sim, pode commitar e seguir com o plano nessa ordem").

**Pergunta.** As execuções de afinação bastam para prever, antes de construir um aprendiz, quanto o aprendizado dentro da execução pode render? Os quatro revisores pediram este diagnóstico.

**Método** (`experiment/run_r6b3_prerun_entrada309.py`):
- Para cada célula e N ∈ {100, 500} execuções de afinação: são N execuções de exploração, com sementes de afinação 300.000.000+ (as mesmas da Entrada 308; com N = 500 o ajuste reproduz o da 308 nas células X25 e X40).
- O modelo de classes latentes é ajustado por EM (K = 3, 5 faixas; o mesmo da Entrada 308).
- No modelo ajustado calculam-se:
  - S_em: a melhor política (t, i), obtida por subida de gradiente como na 308;
  - B_em: o Bayes-ótimo exato, com G = 30;
  - O_em: o oráculo.
- Diagnósticos: Hhat = B_em − S_em (a camada prevista) e Uhat = O_em − S_em.
- A comparação é com a camada verdadeira H = B* − (t, i), já calculada nas Entradas 304, 305 e 307.
- Nenhum aprendiz é simulado.

**Células (22):**
- verdade multiplicativa em X10, X25, X40 e XN200;
- espalhamento s ∈ {1.5, 3, 10, 30} × T ∈ {1000, 2500, 4000} com n = 100;
- verdades both, shape e add em X25 e X40.

X400 fica de fora por custo: o B* no modelo ajustado leva cerca de 3 h por ajuste. Decidido antes de rodar.

**Previsões e regras:** `results/entrada309_predictions.csv` (P309-1 a P309-6).

**Hashes:** `results/entrada309_prereg_hashes.txt` (congelado em 2026-12-22T17:40:06Z).

**Piloto, divulgado.** Antes de fixar as previsões rodei 3 células com N = 500 e sementes de PILOTO (7.000.000+, separadas das de afinação):

| célula | Hhat | Uhat | H verdadeiro (das entradas anteriores) |
|---|---|---|---|
| mult X25 | 1.640 | 3.211 | 1.179 |
| spread T1000 s = 1.5 | 0.040 | 0.248 | 0.004 |
| mult XN200 | 1.046 | 1.814 | 0.828 |

A previsão P309-4 (superestimação) se apoia neste piloto. Depois do piloto, o desenho foi reduzido de N ∈ {100, 250, 500} com X400 para N ∈ {100, 500} sem X400, por tempo: o XN200 levou 2.791 s na máquina compartilhada. O piloto não entra na avaliação.

**Execução:** no máximo 2 workers, prioridade BelowNormal.
