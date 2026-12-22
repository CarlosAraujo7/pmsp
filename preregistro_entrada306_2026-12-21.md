# Pre-registro da Entrada 306 (Ciclo 69): certificacao do degrau (t, i) do laboratorio

Data: 2026-12-21. Origem: camada B1 do plano da quinta revisao cega (revisao_cega_cec_2026-12-21.md), aprovado pelo Carlos ("Sim, pode commitar e seguir com o plano nessa ordem").

Critica: o degrau (t, i) e' achado por subida de gradiente (limite inferior), logo a camada do historico B* - (t, i) e' um limite superior; o refinamento para 200 blocos (Entrada 303) cobre a resolucao, nao otimos locais.

Desenho (experiment/run_cycle69_ti_cert_entrada306.py, pmsp/lo_ti_cert.py, testes em tests/test_lo_ti_cert_entrada306.py):
- tiny: 12 celulas minusculas; referencia = maximo de (todos os vertices, 4096 politicas randomizadas, subida a partir do melhor vertice e de 20 pontos aleatorios, subidas do laboratorio); comparada com a melhor subida a partir dos pontos iniciais do laboratorio. Com blocos o objetivo nao e' multilinear (o otimo pode ser interior: visto no teste de fumaca, n=6, T=15, 2 blocos: vertice 80.922 < interior 80.944), por isso a referencia nao e' um otimo certificado, e' a melhor busca multipla.
- main: X10, X25, X40 com tres pontos iniciais novos e a continuacao da politica guardada (600 iteracoes); XN200 (600) e X400 (300) so' a continuacao. Maximo de 2 workers, prioridade abaixo do normal.
- Limite: nao e' um limite superior da melhor politica (t, i) (uma relaxacao de informacao ficaria para a versao de periodico).

Previsoes: results/entrada306_predictions.csv (P306-1..4). Hashes: results/entrada306_prereg_hashes.txt, gravados antes de rodar.
