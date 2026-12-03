#!/usr/bin/env bash
# Ciclo 61b (Entrada 298): confirmacao da sonda e compromisso em instancias NOVAS do BBOB (16-25), com os modelos de classe da Entrada 297 sem reajuste. Prioridade abaixo do normal (definida pelo executor).
# 1) sondas (mix em K = 200 e fixed no K escolhido so' no ajuste); 2) controles (aleatorio por geracao e as cinco estrategias fixas); 3) relatorio registrado.
# Uso: bash experiment/pipeline_cycle62_de_fresh_entrada298.sh [processos]
set -u
cd "$(dirname "$0")/.."
W=${1:-4}
python -u -m experiment.run_cycle62_de_fresh_entrada298 --stage probe --workers "$W"
python -u -m experiment.run_cycle62_de_fresh_entrada298 --stage controls --workers "$W"
python -u -m analysis.report_entrada298_fresh
echo "PIPELINE 298 COMPLETO"
