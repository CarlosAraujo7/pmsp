#!/usr/bin/env bash
# Compila a nota de provas: bash cec/build_proofs_v17.sh  (com nome) | bash cec/build_proofs_v17.sh anon  (material suplementar anonimo)
set -u
export PATH="/c/Users/vinic/AppData/Local/Programs/MiKTeX/miktex/bin/x64:$PATH"
cd "$(dirname "$0")"
NAME=proofs_v17
if [ "${1:-}" = "anon" ]; then NAME=proofs_v17_anon; sed -e 's/\\anonfalse/\\anontrue/' proofs_v17.tex > $NAME.tex; fi
for k in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error $NAME.tex > $NAME.build.log 2>&1 || { tail -15 $NAME.build.log; exit 1; }; done
echo "== $NAME: $(pdfinfo $NAME.pdf | awk '/Pages/{print $2}') paginas; overfull: $(grep -c 'Overfull' $NAME.log); indefinidas: $(grep -c 'undefined' $NAME.log)"
