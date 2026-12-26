#!/usr/bin/env bash
# Gate M4 (docs/M4.md). Passi:
#   1. V2: fw_dot da solo, poi i due mutanti (devono essere ROSSI);
#   2. V1: tutto il gate M3 senza S3 (256 token, [M3.2], S4, S1, S2);
#   3. V3 e V4: tre giri di M3, M4 e llama.cpp, poi verifica del documento.
# Uso:  WWRR_GGUF=weights/qwen2.5-0.5b-fp16.gguf bash prove/gate_m4.sh
# Variabili: WWRR_TMP (default /c/tmp/wwrr-m4), WWRR_LLAMA, PYTHON.
# EXIT 0 verde; 1 rosso; 2 incompleto (WWRR_GGUF assente) o errore di
# misura; 3 misura non conclusiva: si ripete.
set -u
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
TMP_M4="${WWRR_TMP:-/c/tmp/wwrr-m4}"
SHA_M3=6d86fdf
AVVISI="-Wall -Wextra -Wpedantic -Werror -std=c11"
FONTI="prove/prova_decode.c src/decode.c src/forward.c src/safetensors.c src/json_min.c"
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) LPSAPI="-lpsapi" ;;
    *) LPSAPI="" ;;
esac
mkdir -p build "$TMP_M4" /c/tmp

rosso() { echo "GATE M4: ROSSO ($1)"; exit 1; }

echo "== 1/3 V2: prodotto scalare e mutanti =="
gcc $AVVISI -O3 -o build/prova_dot.exe prove/prova_dot.c -lm || rosso "compilazione"
./build/prova_dot.exe || rosso "V2"
"$PY" strumenti/crea_mutanti_m4.py "$TMP_M4" || rosso "creazione mutanti"
for m in coda_persa corsia_persa; do
    d="$TMP_M4/$m"
    gcc $AVVISI -O3 -o "$d/prova_dot.exe" "$d/prove/prova_dot.c" -lm \
        || rosso "compilazione del mutante $m"
    "$d/prova_dot.exe" > "$d/v2.txt"
    [ $? -eq 1 ] || rosso "il mutante $m passa V2"
    echo "mutante $m: rosso su V2, come atteso ($(tail -1 "$d/v2.txt"))"
done
d="$TMP_M4/corsia_persa"
(cd "$d" && gcc $AVVISI -O3 -o prova_decode.exe $FONTI -lm $LPSAPI) \
    || rosso "compilazione del mutante corsia_persa"
"$d/prova_decode.exe" weights/config.json weights/model.safetensors \
    fixture/generazione_riferimento.json > "$d/token.txt" 2>&1
[ $? -eq 1 ] || rosso "corsia_persa: atteso EXIT 1 sui token"
grep -q "\[FALLITO\] \[M3.1\]" "$d/token.txt" \
    || rosso "corsia_persa: rosso, ma non sui token"
echo "mutante corsia_persa: rosso anche sui token, come atteso"

echo "== 2/3 V1: gate M3 senza S3 =="
env -u WWRR_GGUF bash prove/gate_m3.sh > "$TMP_M4/gate_m3.txt" 2>&1
rc=$?
grep -E "token identici al riferimento:|delta max \[M3.2\]|picco RSS|gate S[12]:" \
    "$TMP_M4/gate_m3.txt" | head -6
# senza GGUF il gate M3 tutto verde esce 2 (S3 non rifatta: vale quella di M3)
[ "$rc" -eq 2 ] && grep -q "tutti i gate eseguiti verdi" "$TMP_M4/gate_m3.txt" \
    || rosso "V1, vedi $TMP_M4/gate_m3.txt"
echo "V1: VERDE"

echo "== 3/3 V3 e V4: velocita' =="
if [ -z "${WWRR_GGUF:-}" ]; then
    echo "GATE M4: INCOMPLETO (WWRR_GGUF non impostato: velocita' non misurata)"
    exit 2
fi
rm -rf "$TMP_M4/m3" && mkdir -p "$TMP_M4/m3"
git archive "$SHA_M3" src prove | tar -x -C "$TMP_M4/m3" || rosso "sorgenti di M3"
(cd "$TMP_M4/m3" && gcc $AVVISI -O2 -o prova_decode.exe $FONTI -lm $LPSAPI) \
    || rosso "compilazione di M3"
gcc $AVVISI -O3 -o build/prova_decode.exe $FONTI -lm $LPSAPI || rosso "compilazione"
"$PY" strumenti/misura_m4.py --m3 "$TMP_M4/m3/prova_decode.exe" \
    --m4 build/prova_decode.exe --gguf "$WWRR_GGUF" \
    ${WWRR_LLAMA:+--llama "$WWRR_LLAMA"}
rc=$?
[ "$rc" -eq 0 ] || { echo "GATE M4: NON VERDE (EXIT $rc)"; exit "$rc"; }
"$PY" strumenti/misura_m4.py --verifica > /dev/null || rosso "documento non allineato"
echo "GATE M4: VERDE"
