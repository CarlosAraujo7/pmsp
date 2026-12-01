#!/usr/bin/env bash
# Ciclo 60, Fase 1 (Entrada 295): o aprendiz com estrutura (Bayes-miope e Thompson) no laboratorio LeadingOnes com qualidade oculta. Prioridade abaixo do normal (definida pelo executor).
# Uso: bash experiment/pipeline_cycle60_lo_bayes_entrada295.sh [processos]
set -u
cd "$(dirname "$0")/.."
W=${1:-4}
python -u -m experiment.run_cycle60_lo_bayes_entrada295 --stage baselines --workers 2
python -u -m experiment.run_cycle60_lo_bayes_entrada295 --stage pairing
python -u -m experiment.run_cycle60_lo_bayes_entrada295 --stage bayes --workers "$W"
python -u -m analysis.report_entrada295_lo_bayes
echo "PIPELINE 295 COMPLETO"
