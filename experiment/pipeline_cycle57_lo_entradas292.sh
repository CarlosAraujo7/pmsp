#!/usr/bin/env bash
# Ciclo 57 (Entradas 292, 292b, 292c): laboratorio LeadingOnes com verdade exata, em ordem. Prioridade abaixo do normal (definida pelos executores).
# 1) valores exatos de todas as celulas (ANTES de qualquer aprendiz; hashes em results/entrada292*_prereg_hashes.txt)
# 2) baterias (cada celula: ajuste, teste, niveis finais por execucao em results/entrada292_lo_runs_<celula>.npz)
# 3) relatorios (previsoes) e a figura do artigo
# Uso: bash experiment/pipeline_cycle57_lo_entradas292.sh
set -u
cd "$(dirname "$0")/.."
python -u -m analysis.lo_cells_entrada292                 # results/entrada292_lo_exact.csv
python -u -m analysis.lo_cells_entrada292b                # results/entrada292b_lo_exact.csv
python -u -m analysis.lo_exact_entrada292c                # results/entrada292c_lo_exact.csv (n = 1600; leva ~15 min)
python -u -m experiment.run_cycle57_lo_entrada292         # as 10 celulas da Entrada 292 (~25 min em tres processos: --cells H10,H25,H40,H60 | P25,P40,X25,X40 | S40,N200)
python -u -m experiment.run_cycle57b_lo_entrada292b       # serie de escala e de deslocamento (X800 e H800 levam ~30 min cada)
python -u -m experiment.run_cycle57c_lo_entrada292c       # teste de cruzamento em n = 1600 (~15 min)
python -u -m analysis.report_entrada292_lo
python -u -m analysis.report_entrada292b_lo
python -u -m analysis.report_entrada292c_lo
python -u -m analysis.make_fig_cec_lo                     # cec/fig_cec_lo.pdf
echo "PIPELINE 292 COMPLETO"
