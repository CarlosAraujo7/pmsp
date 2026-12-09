#!/usr/bin/env bash
# Ciclo 63 (Entrada 300): laboratorio 2, a escada de informacao (tempo -> estado -> historia -> q conhecido). Prioridade abaixo do normal (definida pelo executor).
# 1) aprendizes novos (rapido); 2) degraus exatos (B* e a melhor politica (t, i) em blocos; X400 leva horas); 3) relatorio registrado.
# Uso: bash experiment/pipeline_cycle63_lo_info_entrada300.sh [processos]
set -u
cd "$(dirname "$0")/.."
W=${1:-4}
python -u -m experiment.run_cycle63_lo_info_entrada300 --stage learn --workers "$W"
python -u -m experiment.run_cycle63_lo_info_entrada300 --stage exact --workers "$W"
python -u -m analysis.report_entrada300_info
echo "PIPELINE 300 COMPLETO"
