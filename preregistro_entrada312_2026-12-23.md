# Pré-registro da Entrada 312: aprendizes com qualidade oculta que deriva

O Carlos aprovou ("Sim, pode seguir com os aprendizes e depois o C3").

**Pergunta.** Na Entrada 311 a camada do histórico cresce com n quando q deriva. Quanto dela os aprendizes captam?

**Aprendizes** (`pmsp/lo_drift_learn.py`). Os quatro primeiros usam as tabelas e os valores de q verdadeiros:

| aprendiz | descrição |
|---|---|
| myopic_static | Bayes-míope que supõe q fixo |
| kg_static | KG da Entrada 305, q fixo |
| myopic_drift | Bayes-míope com o modelo verdadeiro de deriva |
| kg_drift | KG com a crença prevista e horizonte efetivo $\sum_{k<H}(1-1.5h)^k$ |
| ctx_ts | Thompson contextual genérico |
| ctx_ts_disc | o mesmo, com esquecimento $\gamma = 1-1.5h$ |
| oracle | só para validação |

**Desenho.** Todo o desenho foi fixado ANTES do piloto e nada foi ajustado depois dele.
- Células: as 9 da Entrada 311.
- 20.000 execuções por aprendiz e célula, com sementes de teste 5.000.000+.
- Captura: $(L-S)/(B-S)$, com S e B exatos da Entrada 311.

**Testes** (`tests/test_lo_drift_learn_entrada312.py`, 4 testes):
- com h = 0, os aprendizes de modelo coincidem, repetição a repetição, com os da Entrada 305;
- o myopic_drift supera o estático sob deriva;
- o oráculo exato limita todos os aprendizes;
- o oráculo simulado bate com o valor exato da Entrada 311 (λ = 2 e λ = 8).

**Piloto, divulgado.** Só n = 100, 20.000 execuções, sementes de piloto 7.500.000.

| aprendiz | λ=0 | λ=2 | λ=8 |
|---|---|---|---|
| myopic_static | +0.08 | −1.10 | −4.17 |
| kg_static | +0.70 | −0.70 | −3.08 |
| myopic_drift | +0.08 | +0.56 | +0.65 |
| kg_drift | +0.70 | +0.14 | +0.15 |
| ctx_ts | −7.2 | −1.27 | −2.06 |
| ctx_ts_disc | −7.2 | −1.24 | −2.29 |

Também medi o tempo em n = 400, com 200 execuções, mas não olhei os resultados.

**Previsões:** `results/entrada312_predictions.csv`.

**Hashes:** `results/entrada312_prereg_hashes.txt`.
