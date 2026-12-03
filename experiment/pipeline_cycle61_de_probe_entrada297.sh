#!/usr/bin/env bash
# Ciclo 61, Fase 3 (Entrada 297): sonda e compromisso no DE/BBOB com o rotulo da funcao oculto. Prioridade abaixo do normal (definida pelo executor).
# 1) ajuste (instancias 1-5, tres comprimentos de sonda, sonda mix e fixa); 2) escolha de K e do encolhimento SO' no ajuste; 3) teste (instancias 6-15) so' no K escolhido; 4) relatorio registrado.
# Uso: bash experiment/pipeline_cycle61_de_probe_entrada297.sh [processos]
set -u
cd "$(dirname "$0")/.."
W=${1:-4}
python -u -m experiment.run_cycle61_de_probe_entrada297 --stage tune --workers "$W"
python -u -m analysis.report_entrada297_de_probe --select
K=$(python -c "import json;print(json.load(open('results/entrada297_selected.json'))['K'])")
python -u -m experiment.run_cycle61_de_probe_entrada297 --stage test --workers "$W" --Ks "$K"
python -u -m analysis.report_entrada297_de_probe
echo "PIPELINE 297 COMPLETO"
