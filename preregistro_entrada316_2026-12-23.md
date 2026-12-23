# Pré-registro da Entrada 316 (camada C1 da sétima revisão): aprendizes com crédito alinhado e que conhecem o tempo, no DE em D = 20

**Pergunta dos revisores (4 de 4).** O resultado negativo da Entrada 314 é sobre aprendizado online ou sobre aprendizes com crédito de taxa de sucesso, desalinhado?

Correção que vale registrar: ql_std, ql_rt e pg já usam o estado de `de_host.state_id`, que inclui o terço de tempo.

**Desenho.** `experiment/run_c1_ctx20_entrada316.py` e `pmsp/de_ctx20.py`.
- Os 7 seletores do hospedeiro com dois créditos:
  - log_incumbent, alinhado por construção; usa f_opt, portanto é um limite superior e não um método praticável;
  - rel_incumbent, praticável.
- Dois aprendizes novos por segmento de tempo, com os cortes do cronograma: seg_eps (ε = 0.1) e seg_ucb, com os três créditos.
- Total de 20 métodos, nas mesmas 720 execuções da Entrada 313.

**Análise.** Pré-especificada em `analysis/eval_entrada316.py`, congelado.

**Testes.** `tests/test_de_ctx20_entrada316.py`, 3 testes. Um deles confere a reprodução exata do hospedeiro com crédito de sucesso.

**Sem piloto.**

**Previsões:** `results/entrada316_predictions.csv`. **Hashes:** `results/entrada316_prereg_hashes.txt`.
