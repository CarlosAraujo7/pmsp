# Pre-registro da Entrada 307 (Ciclo 70): o KG ajustado com o modelo errado

Data: 2026-12-22. Origem: camada C1 do plano da quinta revisao cega (revisao_cega_cec_2026-12-21.md), aprovado pelo Carlos ("Sim, pode commitar e seguir com o plano nessa ordem"). Pedido dos quatro revisores: o modelo ajustado das Entradas 302-305 tem a mesma forma da verdade (q multiplica so' o RLS_2); falta o teste com a forma errada.

Desenho (experiment/run_cycle70_misspec_entrada307.py; modulo pmsp/lo_misspec.py; testes tests/test_lo_misspec_entrada307.py, que mostram que com a verdade multiplicativa os simuladores novos reproduzem os antigos repeticao a repeticao):
- verdades: both (P1 * q^-1/2, P2 * q: o RLS_1 tambem informa), shape (P2 * q^(2i/n - 1): muda a forma), add (P2 + 0,15 (q-1)/(q+1): efeito aditivo); q em {0,3; 1; 3} equiprovaveis;
- celulas X25 (n=100, T=2500) e X40 (n=100, T=4000);
- degraus exatos sob a verdade (oraculo, B* com os dois operadores informativos, (t,i) por subida de gradiente) e, a partir de 500 execucoes de afinacao, o modelo multiplicativo ajustado, a politica plug-in (t,i), KG e Bayes-miope ajustados e a politica B* planejada no modelo ajustado (20.000 execucoes pareadas).
- No maximo 2 workers, prioridade abaixo do normal; roda depois da Entrada 306 (para nao passar de 2 workers).
- Os valores das verdades (expoente -1/2, 2i/n - 1, deslocamento 0,15) foram fixados antes de rodar qualquer celula; o unico teste executado foi o de fumaca em n = 30 com sementes de piloto (7.000.000+).

Previsoes: results/entrada307_predictions.csv (P307-1..5). Hashes: results/entrada307_prereg_hashes.txt.
