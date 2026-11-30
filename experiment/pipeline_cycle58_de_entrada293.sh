#!/usr/bin/env bash
# Ciclo 58 (Entrada 293): escada de politicas e aprendizes ajustados por funcao no DE/BBOB. Estagios em sequencia, prioridade abaixo do normal (definida pelo executor).
# Uso: bash experiment/pipeline_cycle58_de_entrada293.sh [processos]
set -u
cd "$(dirname "$0")/.."
W=${1:-4}
python -u -m experiment.run_cycle58_de_entrada293 --stage ladder_tune --workers "$W"
python -u -m experiment.run_cycle58_de_entrada293 --stage learn_tune --workers "$W"
python -u -m experiment.run_cycle58_de_entrada293 --stage ladder_test --workers "$W"
python -u -m experiment.run_cycle58_de_entrada293 --stage learn_test --workers "$W"
python -u -m analysis.report_entrada293_de
echo "PIPELINE 293 COMPLETO"
