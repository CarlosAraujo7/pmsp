#!/usr/bin/env bash
# Ciclo 59, controle do espaco de acoes (Entrada 294c): a distribuicao estatica validada contra JADE e SHADE. Prioridade abaixo do normal (definida pelo executor).
# Uso: bash experiment/pipeline_cycle59b_dist_entrada294c.sh [processos]
set -u
cd "$(dirname "$0")/.."
W=${1:-4}
python -u -m experiment.run_cycle59b_dist_entrada294c --stage dist_tune --workers "$W"
python -u -m experiment.run_cycle59b_dist_entrada294c --stage dist_test --workers "$W"
python -u -m analysis.report_entrada294c_dist
echo "PIPELINE 294c COMPLETO"
