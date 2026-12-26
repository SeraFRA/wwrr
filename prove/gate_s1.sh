#!/usr/bin/env bash
# Gate S1 completo di wwrr (M1): compila pulito con i flag di contratto,
# crea i tre mutanti FUORI dall'albero (/c/tmp/wwrr-mutanti) e gira il banco.
# EXIT != 0 se una qualsiasi aspettativa fallisce (reale rosso, mutante
# accettato, compilazione con warning). Uso: bash prove/gate_s1.sh
# PYTHON puo' indicare l'interprete (default: python in PATH).
set -u
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
MUT=/c/tmp/wwrr-mutanti

echo "== 1/3 compilazione (gcc -Wall -Wextra -Wpedantic -Werror -std=c11) =="
mkdir -p build
if ! gcc -Wall -Wextra -Wpedantic -Werror -std=c11 \
    -o build/prova_loader.exe prove/prova_loader.c src/safetensors.c src/json_min.c; then
    echo "COMPILAZIONE FALLITA (o warning: con -Werror sono errori)"
    exit 1
fi
echo "compilazione pulita: zero warning"

echo "== 2/3 creazione mutanti fuori albero =="
if ! "$PY" strumenti/crea_mutanti.py "$MUT"; then
    echo "CREAZIONE MUTANTI FALLITA"
    exit 1
fi

echo "== 3/3 banco: reale verde + ogni mutante rosso =="
./build/prova_loader.exe --gate \
    weights/model.safetensors \
    "$MUT/troncato.safetensors" \
    "$MUT/header_corrotto.safetensors" \
    "$MUT/offset_oltre_eof.safetensors"
