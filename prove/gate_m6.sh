#!/usr/bin/env bash
# Gate M6 (docs/M6.md), coi pesi Instruct in weights/instruct. Passi:
#   1. C1-C5: formato, messaggi ostili, forward, risposte, memoria;
#   2. C6: conversazione da 4096 token;
#   3. i quattro mutanti (devono essere ROSSI sui gate dichiarati);
#   4. C7: il programma;
#   5. C8: tutto il gate M5.
# Uso:  bash prove/gate_m6.sh
# Variabili: WWRR_TMP6 (default /c/tmp/wwrr-m6), PYTHON; WWRR_SENZA_M5=1 salta
# il passo 5 (la CI lo fa in un altro job).
# EXIT 0 verde, 1 rosso, 2 incompleto (passo 5 saltato).
set -u
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
TMP_M6="${WWRR_TMP6:-/c/tmp/wwrr-m6}"
AVVISI="-Wall -Wextra -Wpedantic -Werror -std=c11 -O3"
FONTI="src/chat.c src/tokenizer.c src/decode.c src/forward.c src/safetensors.c src/json_min.c"
CASI="fixture/chat.json fixture/chat_riferimento.json"
PESI="$PWD/weights/instruct"
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) LPSAPI="-lpsapi"; LSHELL="-lshell32" ;;
    *) LPSAPI=""; LSHELL="" ;;
esac
export PYTHONIOENCODING=utf-8
mkdir -p build "$TMP_M6"

rosso() { echo "GATE M6: ROSSO ($1)"; exit 1; }

echo "== 1/5 C1-C5 =="
gcc $AVVISI -o build/prova_chat.exe prove/prova_chat.c $FONTI -lm $LPSAPI \
    || rosso "compilazione"
./build/prova_chat.exe "$PESI" $CASI || rosso "C1-C5"

echo "== 2/5 C6: conversazione piena =="
./build/prova_chat.exe "$PESI" $CASI --piena || rosso "C6"

echo "== 3/5 mutanti (prime 2 conversazioni) =="
"$PY" strumenti/crea_mutanti_m6.py "$TMP_M6" || rosso "creazione mutanti"
# mutante, gate che devono diventare rossi
while read -r m gate; do
    d="$TMP_M6/$m"
    (cd "$d" && gcc $AVVISI -o prova.exe prove/prova_chat.c $FONTI -lm $LPSAPI) \
        || rosso "compilazione del mutante $m"
    "$d/prova.exe" "$PESI" $CASI 2 > "$d/out.txt" 2>&1
    [ $? -eq 1 ] || rosso "$m: atteso EXIT 1, vedi $d/out.txt"
    for g in $gate; do
        grep -qE "^  \[FALLITO\] $g " "$d/out.txt" || rosso "$m: $g non e' rosso"
    done
    echo "mutante $m: rosso su $gate, come atteso"
done <<FINE
turno_aperto C4 C5
penalita_monca C4
speciali_accesi C2
turno_da_capo C4 C5
FINE

echo "== 4/5 C7: programma =="
gcc $AVVISI -o build/wwrr.exe src/*.c -lm $LSHELL || rosso "compilazione"
"$PY" strumenti/prova_chat_programma.py build/wwrr.exe "$PESI" $CASI \
    || rosso "C7"

echo "== 5/5 C8: gate M5 =="
if [ -n "${WWRR_SENZA_M5:-}" ]; then
    echo "GATE M6: INCOMPLETO (C1-C7 verdi, C8 saltato su richiesta)"
    exit 2
fi
bash prove/gate_m5.sh > "$TMP_M6/gate_m5.txt" 2>&1 \
    || rosso "C8, vedi $TMP_M6/gate_m5.txt"
grep -E "ESITO|token identici|GATE M5" "$TMP_M6/gate_m5.txt"
echo "GATE M6: VERDE"
