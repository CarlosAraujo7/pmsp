#!/usr/bin/env bash
# Ciclo 59 (Entrada 294): controle de parametros no DE/BBOB (jDE, JADE e SHADE contra a escada de pares (F, CR) validados). Estagios em sequencia, prioridade abaixo do normal (definida pelo executor).
# Uso: bash experiment/pipeline_cycle59_de_pc_entrada294.sh [processos]
set -u
cd "$(dirname "$0")/.."
W=${1:-4}
python -u -m experiment.run_cycle59_de_pc_entrada294 --stage grid_tune --workers "$W"
python -u -m experiment.run_cycle59_de_pc_entrada294 --stage ladder_tune --workers "$W"
python -u -m experiment.run_cycle59_de_pc_entrada294 --stage learn_tune --workers "$W"
python -u -m experiment.run_cycle59_de_pc_entrada294 --stage test --workers "$W"
python -u -m analysis.report_entrada294_de_pc
echo "PIPELINE 294 COMPLETO"
