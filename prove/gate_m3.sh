#!/usr/bin/env bash
# Gate M3 completo di wwrr (docs/M3.md, gate preregistrati in sez. 2-3):
# compila pulito con i flag di contratto (-Wall -Wextra -Wpedantic -Werror
# -std=c11 -O2; MAI -ffast-math), gira il banco sul codice vero (atteso
# VERDE, EXIT 0: correttezza 256/256, [M3.2], [M3.3], S4 e tempi della
# nostra parte), pois SUBITO DOPO misura S3 contro llama.cpp b13721 -t 1
# (llama-completion -no-cnv, vedi strumenti/misura_s3.py) — ordine voluto
# per la SESSIONE UNICA RAVVICINATA dichiarata in docs/M3.md: i nostri
# tempi e le run baseline sono a pochi secondi di distanza, prima dei
# mutanti e delle regressioni che scaldano la macchina. Poi mutanti fuori
# albero (attesi ROSSI, EXIT != 0, con la firma dichiarata) e regressioni
# S1/S2 (forward.c e' stato esteso in M3: il gate S2 deve restare verde).
# EXIT: 0 = tutto verde inclusa S3; 1 = un gate eseguito ROSSO (soglia
# fallita, compresa S3 sotto il 20% — pubblicato comunque); 2 = INCOMPLETO
# (S3 non eseguito: WWRR_GGUF non impostato — uno stato non verificato non
# e' verde).
# Uso: bash prove/gate_m3.sh [DIR_MUTANTI]
#      WWRR_GGUF=/percorso/modello.gguf bash prove/gate_m3.sh   # con S3
set -u
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
MUT="${1:-/c/tmp/wwrr-m3-mutanti}"
CFLAGS="-Wall -Wextra -Wpedantic -Werror -std=c11 -O3"  # -O2 fino a M3; -O3 da M4 (docs/M4.md)
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) LPSAPI="-lpsapi" ;;  # picco RSS nel banco (dichiarato)
    *) LPSAPI="" ;;
esac

fail=0
BANCO_OUT="${WWRR_BANCO_OUT:-/c/tmp/wwrr-m3-banco.txt}"

echo "== 1/5 compilazione pulita del banco M3 =="
mkdir -p build
if ! gcc $CFLAGS -o build/prova_decode.exe \
    prove/prova_decode.c src/decode.c src/forward.c src/safetensors.c src/json_min.c \
    -lm $LPSAPI; then
    echo "COMPILAZIONE FALLITA (o warning: con -Werror sono errori)"
    exit 1
fi
echo "compilazione pulita: zero warning"

echo "== 2/5 banco sul codice vero (atteso VERDE, EXIT 0) =="
if ./build/prova_decode.exe weights/config.json weights/model.safetensors \
        fixture/generazione_riferimento.json > "$BANCO_OUT" 2>&1; then
    echo "codice vero: VERDE (EXIT 0) OK"
else
    rc=$?
    echo "codice vero: ROSSO (EXIT=$rc) -> GATE ROSSO"
    fail=1
fi
grep -E "token identici al riferimento:|delta max \[M3.2\]|picco RSS processo|ESITO M3" \
    "$BANCO_OUT" | sed 's/^/    /'

echo "== 3/5 misura S3 SUBITO DOPO il banco (sessione unica ravvicinata) =="
S3_ESEGUITO=0
if [ -n "${WWRR_GGUF:-}" ]; then
    S3_ESEGUITO=1
    if "$PY" strumenti/misura_s3.py --banco "$BANCO_OUT" --gguf "$WWRR_GGUF" \
            --out prove/estratto_s3.tsv; then
        echo "S3: EXIT 0 (soglia rispettata)"
    else
        echo "S3: EXIT != 0 (soglia non rispettata o errore di misura) -> GATE ROSSO"
        fail=1
    fi
else
    echo "S3 NON ESEGUITO in questo run: WWRR_GGUF non impostato."
    echo "La provenance del GGUF (repo/revisione/sha256, variante e perche') va"
    echo "dichiarata in docs/AMBIENTE.md PRIMA della misura — vedi docs/M3.md sez. 2."
fi

echo "== 4/5 mutanti fuori albero (creazione + ogni mutante ROSSO con firma) =="
if ! "$PY" strumenti/crea_mutanti_m3.py "$MUT"; then
    echo "CREAZIONE MUTANTI FALLITA"
    exit 1
fi
for m in rope_pos_sbagliata cache_v_non_scritta cache_non_azzerata; do
    d="$MUT/$m"
    echo "--- mutante $m ---"
    if ! gcc $CFLAGS -o "$d/prova_decode.exe" \
        "$d/prove/prova_decode.c" "$d/src/decode.c" "$d/src/forward.c" \
        "$d/src/safetensors.c" "$d/src/json_min.c" -lm $LPSAPI; then
        echo "COMPILAZIONE DEL MUTANTE $m FALLITA -> GATE ROSSO"
        fail=1
        continue
    fi
    if "$d/prova_decode.exe" weights/config.json weights/model.safetensors \
            fixture/generazione_riferimento.json > "$d/output.txt" 2>&1; then
        echo "MUTANTE $m: VERDE (EXIT 0) -> GATE ROSSO (doveva fallire)"
        fail=1
        continue
    else
        # cattura nel ramo else: dopo il fi $? varrebbe 0 (stato del if
        # stesso), non il codice del mutante — bug visto in M3, registrato
        # in didattica/post-mortem.md
        rc=$?
    fi
    echo "MUTANTE $m: EXIT=$rc (rosso atteso) — firme:"
    grep -E "\[FALLITO\]|prima divergenza|token identici al riferimento:|ESITO M3" \
        "$d/output.txt" | head -14 | sed 's/^/    /'
    case "$m" in
        rope_pos_sbagliata|cache_v_non_scritta)
            # firma dichiarata: prefill indistinguibile ([M3.2] verde su tutti
            # gli 8 prompt) e NESSUNA divergenza all'indice 0 (il token 1 esce
            # dai logits di prefill, identici); divergenza dal decoding
            ok32=$(grep -c "\[OK\].*\[M3.2\]" "$d/output.txt")
            div0=$(grep -c "prima divergenza indice 0:" "$d/output.txt")
            if [ "$ok32" -eq 8 ] && [ "$div0" -eq 0 ]; then
                echo "    firma dichiarata OK ([M3.2] 8/8 verde, 0 divergenze all'indice 0)"
            else
                echo "    FIRMA NON CONFORME ([M3.2] ok=$ok32/8, divergenze indice 0=$div0) -> GATE ROSSO"
                fail=1
            fi
            ;;
        cache_non_azzerata)
            # firma dichiarata: prompt 1 verde (unico [OK] su [M3.1]), le
            # divergenze arrivano dal secondo prompt in poi
            okm31=$(grep -c "\[OK\].*\[M3.1\]" "$d/output.txt")
            if [ "$okm31" -eq 1 ]; then
                echo "    firma dichiarata OK (solo il prompt 1 verde su [M3.1])"
            else
                echo "    FIRMA NON CONFORME ([M3.1] ok=$okm31, atteso 1) -> GATE ROSSO"
                fail=1
            fi
            ;;
    esac
done

echo "== 5/5 regressioni gate S1 e S2 (forward.c esteso in M3) =="
if bash prove/gate_s1.sh > /c/tmp/wwrr-m3-gate_s1.txt 2>&1; then
    echo "gate S1: VERDE OK"
else
    echo "gate S1: ROSSO -> GATE ROSSO"
    fail=1
fi
if bash prove/gate_s2.sh > /c/tmp/wwrr-m3-gate_s2.txt 2>&1; then
    echo "gate S2: VERDE OK"
else
    echo "gate S2: ROSSO -> GATE ROSSO"
    fail=1
fi

if [ "$fail" -ne 0 ]; then
    echo "GATE M3: ROSSO"
    exit 1
fi
if [ "$S3_ESEGUITO" -eq 0 ]; then
    # uno stato non verificato non e' verde: il gate complessivo resta
    # INCOMPLETO (EXIT 2, diverso da 1 = soglia fallita) finche' S3 non
    # viene misurato o l'umano accetta formalmente il limite dichiarato
    echo "GATE M3: INCOMPLETO — tutti i gate eseguiti verdi, ma S3 NON e' stato"
    echo "misurato (WWRR_GGUF non impostato; limite dichiarato in docs/M3.md)."
    exit 2
fi
echo "GATE M3: VERDE"
exit 0
