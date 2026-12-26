#!/usr/bin/env bash
# Gate M5 (docs/M5.md). Passi:
#   1. V1: lettore JSON;
#   2. V2-V6: tokenizer contro il riferimento, sul vocabolario vero;
#   3. i quattro mutanti (devono essere ROSSI sul gate dichiarato);
#   4. V7: il programma, dal testo al testo;
#   5. V8: tutto il gate M3 senza S3 (256 token, S4, S1, S2).
# Uso:  bash prove/gate_m5.sh
# Variabili: WWRR_TMP (default /c/tmp/wwrr-m5), PYTHON.
# EXIT 0 verde, 1 rosso.
set -u
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
TMP_M5="${WWRR_TMP:-/c/tmp/wwrr-m5}"
AVVISI="-Wall -Wextra -Wpedantic -Werror -std=c11 -O3"
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) LSHELL="-lshell32" ;;
    *) LSHELL="" ;;
esac
CASI="$TMP_M5/casi"
export PYTHONIOENCODING=utf-8
mkdir -p build "$CASI" /c/tmp

rosso() { echo "GATE M5: ROSSO ($1)"; exit 1; }

echo "== 1/5 V1: lettore JSON =="
gcc $AVVISI -o build/prova_json.exe prove/prova_json.c src/json_min.c \
    || rosso "compilazione"
./build/prova_json.exe || rosso "V1"

echo "== 2/5 V2-V6: tokenizer contro il riferimento =="
"$PY" strumenti/riferimento_tokenizer.py weights "$CASI" || rosso "riferimento"
gcc $AVVISI -o build/prova_tokenizer.exe prove/prova_tokenizer.c \
    src/tokenizer.c src/json_min.c || rosso "compilazione"
./build/prova_tokenizer.exe weights "$CASI/unicode.bin" "$CASI/difficili.bin" \
    "$CASI/casuali.bin" || rosso "V2-V6"

echo "== 3/5 mutanti =="
"$PY" strumenti/crea_mutanti_m5.py "$TMP_M5" || rosso "creazione mutanti"
# mutante, file dei casi, gate che deve diventare rosso
while read -r m casi gate; do
    d="$TMP_M5/$m"
    gcc $AVVISI -o "$d/prova.exe" "$d/prove/prova_tokenizer.c" \
        "$d/src/tokenizer.c" "$d/src/json_min.c" \
        || rosso "compilazione del mutante $m"
    "$d/prova.exe" weights "$CASI/$casi.bin" > "$d/$casi.txt"
    [ $? -eq 1 ] || rosso "$m su $casi: atteso EXIT 1"
    riga=$(grep -E "^  \[FALLITO\] $gate: [1-9]" "$d/$casi.txt") \
        || rosso "$m su $casi: rosso, ma non su «$gate»"
    echo "mutante $m su $casi: rosso come atteso,${riga#*\]}"
done <<FINE
senza_nfc unicode id identici al riferimento
senza_nfc casuali id identici al riferimento
prima_coppia casuali id identici al riferimento
spazio_finale casuali id identici al riferimento
posizioni_nfc casuali posizioni
FINE

echo "== 4/5 V7: programma =="
gcc $AVVISI -o build/wwrr.exe src/wwrr.c src/tokenizer.c src/decode.c \
    src/forward.c src/safetensors.c src/json_min.c -lm $LSHELL \
    || rosso "compilazione"
"$PY" strumenti/prova_programma.py build/wwrr.exe weights \
    fixture/generazione_riferimento.json || rosso "V7"

echo "== 5/5 V8: gate M3 senza S3 =="
env -u WWRR_GGUF bash prove/gate_m3.sh > "$TMP_M5/gate_m3.txt" 2>&1
rc=$?
grep -E "token identici al riferimento:|delta max \[M3.2\]|picco RSS|gate S[12]:" \
    "$TMP_M5/gate_m3.txt" | head -6
# senza GGUF il gate M3 tutto verde esce 2 (S3 non rifatta)
[ "$rc" -eq 2 ] && grep -q "tutti i gate eseguiti verdi" "$TMP_M5/gate_m3.txt" \
    || rosso "V8, vedi $TMP_M5/gate_m3.txt"
echo "GATE M5: VERDE"
