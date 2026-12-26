#!/usr/bin/env python3
"""ONE-SHOT (gia' eseguito in M2, tenuto come record della trasformazione):
refactor che ha spostato il parser JSON minimo da src/safetensors.c a
src/json_min.c/.h (una sola fonte di verita'). Replacements ESATTI con
asserzione di occorrenza unica (lezione del post-mortem M1: mai replace
globali alla cieca). Il gate S1 e' stato riguadagnato verde dopo il refactor.
Non rieseguire sul file gia' refattorizzato: le ancore non esistono piu'."""

import sys
from pathlib import Path

P = Path(__file__).resolve().parent.parent / "src" / "safetensors.c"
src = P.read_text(encoding="utf-8")


def rep(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, "attese %d occorrenze, trovate %d per: %r" % (count, n, old[:80])
    src = src.replace(old, new)


# --- 1. testata: commento + include + arena + DOM (tutto spostato in json_min) ---
marker_dtype = """/* ------------------------------------------------------------------ */
/* dtype                                                               */
/* ------------------------------------------------------------------ */"""
i = src.index(marker_dtype)
testata_nuova = """/*
 * safetensors.c — loader safetensors minimo per wwrr (M1, gate S1).
 * Contratto R1-R6 in safetensors.h. C11 puro, solo stdlib.
 *
 * Il parser JSON minimo NON vive piu' qui: dal M2 e' in src/json_min.c/.h
 * (codice spostato identico, prefisso jm_), riusato anche dal forward e
 * dal banco S2. Limiti del parser dichiarati in testa a json_min.h.
 * Qui restano: validazione R1-R6, dtype, I/O, API pubblica.
 */

#include "safetensors.h"

#include "json_min.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

"""
src = testata_nuova + src[i:]

# --- 2. obj_get statico -> jm_obj_get di json_min.h ---
rep("""static jval *obj_get(jval *obj, const char *key)
{
    size_t i;
    for (i = 0; i < obj->n_pairs; i++) {
        if (strcmp(obj->pairs[i].key, key) == 0) {
            return obj->pairs[i].val;
        }
    }
    return NULL;
}

""", "")

# --- 3. rename dei tipi/costanti rimasti ---
for old, new in (
    ("jval", "jm_val"),
    ("J_NULL", "JM_NULL"),
    ("J_BOOL", "JM_BOOL"),
    ("J_NUM", "JM_NUM"),
    ("J_STR", "JM_STR"),
    ("J_ARR", "JM_ARR"),
    ("J_OBJ", "JM_OBJ"),
    ("obj_get(", "jm_obj_get("),
):
    src = src.replace(old, new)

# --- 4. st_load: arena/parser -> jm_arena/jm_parse ---
rep("""    arena ar;
    parser p;
    jm_val *root = NULL;""",
    """    jm_arena ar;
    jm_val *root = NULL;""")

rep("""    p.start = (const char *)hbuf;
    p.cur = (const char *)hbuf;
    p.end = (const char *)hbuf + n;
    p.ar = &ar;
    p.err = err;
    p.errcap = errcap;
    root = parse_value(&p, 0);
    if (root == NULL) {
        /* err gia' compilato da perr */
        goto fine;
    }
    skip_ws(&p);
    if (p.cur != p.end) {
        perr(&p, "spazzatura dopo la radice JSON");
        goto fine;
    }""",
    """    root = jm_parse((const char *)hbuf, (size_t)n, &ar, err, errcap);
    if (root == NULL) {
        /* err gia' compilato da jm_parse (che controlla anche la
         * spazzatura dopo la radice) */
        goto fine;
    }""")

rep("    ar_free(&ar);", "    jm_arena_free(&ar);")

P.write_text(src, encoding="utf-8", newline="\r\n")  # working tree CRLF, come il repo
print("safetensors.c riscritto: %d byte" % len(src.encode("utf-8")))

# controllo: non deve restare nessun simbolo del parser vecchio
for simbolo in ("parse_value", "parse_string", "parse_number", "ar_alloc",
                "JSON_MAX_DEPTH", "jm_parser", "perr(", "skip_ws"):
    if simbolo in src:
        print("ATTENZIONE: rimasto %r in safetensors.c" % simbolo)
        sys.exit(1)
print("nessun simbolo del parser vecchio rimasto: OK")
