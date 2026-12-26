#!/usr/bin/env bash
# Gate S2 completo di wwrr (M2): compila pulito con i flag di contratto
# (-Wall -Wextra -Wpedantic -Werror -std=c11; -O2 dichiarato in M2: il
# forward naive single-thread e' inutilizzabile senza ottimizzazione; MAI
# -ffast-math, cambierebbe la numerica), gira il banco sul codice vero
# (atteso VERDE, EXIT 0), poi compila e gira OGNI mutante fuori albero
# (atteso ROSSO, EXIT != 0) stampandone il riepilogo: un rosso deve essere
# per il motivo dichiarato, non per un altro.
# EXIT != 0 se una qualsiasi aspettativa fallisce.
# Uso: bash prove/gate_s2.sh [DIR_MUTANTI]   (default /c/tmp/wwrr-m2-mutanti)
set -u
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
MUT="${1:-/c/tmp/wwrr-m2-mutanti}"
CFLAGS="-Wall -Wextra -Wpedantic -Werror -std=c11 -O3"  # -O2 fino a M3; -O3 da M4 (docs/M4.md)
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) LPSAPI="-lpsapi" ;;  # picco RSS nel banco (dichiarato)
    *) LPSAPI="" ;;
esac

fail=0

echo "== 1/4 compilazione pulita del banco =="
mkdir -p build
if ! gcc $CFLAGS -o build/prova_forward.exe \
    prove/prova_forward.c src/forward.c src/safetensors.c src/json_min.c \
    -lm $LPSAPI; then
    echo "COMPILAZIONE FALLITA (o warning: con -Werror sono errori)"
    exit 1
fi
echo "compilazione pulita: zero warning"

echo "== 2/4 banco sul codice vero (atteso VERDE, EXIT 0) =="
if ./build/prova_forward.exe weights/config.json weights/model.safetensors \
        fixture/riferimento.json; then
    echo "codice vero: VERDE (EXIT 0) OK"
else
    echo "codice vero: ROSSO (EXIT=$?) -> GATE ROSSO"
    fail=1
fi

echo "== 3/4 creazione mutanti fuori albero =="
if ! "$PY" strumenti/crea_mutanti_m2.py "$MUT"; then
    echo "CREAZIONE MUTANTI FALLITA"
    exit 1
fi

echo "== 4/4 ogni mutante deve essere ROSSO (EXIT != 0) =="
for m in rope_assente residual_mancante bf16_approssimato; do
    d="$MUT/$m"
    echo "--- mutante $m ---"
    if ! gcc $CFLAGS -o "$d/prova_forward.exe" \
        "$d/prove/prova_forward.c" "$d/src/forward.c" \
        "$d/src/safetensors.c" "$d/src/json_min.c" -lm $LPSAPI; then
        echo "COMPILAZIONE DEL MUTANTE $m FALLITA -> GATE ROSSO"
        fail=1
        continue
    fi
    if "$d/prova_forward.exe" weights/config.json weights/model.safetensors \
            fixture/riferimento.json > "$d/output.txt" 2>&1; then
        echo "MUTANTE $m: VERDE (EXIT 0) -> GATE ROSSO (doveva fallire)"
        fail=1
    else
        rc=$?
        echo "MUTANTE $m: EXIT=$rc (rosso atteso) OK — riepilogo:"
        grep -E "prompt con top-1|delta max complessiva|ESITO S2" "$d/output.txt" \
            | sed 's/^/    /'
    fi
done

echo "== gate S1 (regressione: il refactor del parser non deve aver rotto M1) =="
if bash prove/gate_s1.sh > /c/tmp/wwrr-m2-gate_s1.txt 2>&1; then
    echo "gate S1: VERDE OK"
else
    echo "gate S1: ROSSO -> GATE ROSSO"
    fail=1
fi

if [ "$fail" -ne 0 ]; then
    echo "GATE S2: ROSSO"
    exit 1
fi
echo "GATE S2: VERDE (codice vero verde, 3 mutanti tutti rossi, S1 ancora verde)"
exit 0
