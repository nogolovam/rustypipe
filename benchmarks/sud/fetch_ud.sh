#!/usr/bin/env bash
# Download UD 2.17 test sets into reference/ud-2.17 (skips those present).
# Usage: bash benchmarks/sud/fetch_ud.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p reference/ud-2.17

for pair in Czech-CAC:cs_cac Czech-FicTree:cs_fictree Czech-PDTC:cs_pdtc Czech-CLTT:cs_cltt \
  German-HDT:de_hdt German-GSD:de_gsd Spanish-AnCora:es_ancora Spanish-GSD:es_gsd \
  Estonian-EDT:et_edt Estonian-EWT:et_ewt Norwegian-Bokmaal:no_bokmaal Norwegian-Nynorsk:no_nynorsk \
  Greek-GDT:el_gdt Greek-GUD:el_gud Greek-Cretan:el_cretan; do
  file=reference/ud-2.17/${pair#*:}-ud-test.conllu
  [ -s "$file" ] && continue
  curl -fsSL -o "$file" "https://raw.githubusercontent.com/UniversalDependencies/UD_${pair%%:*}/r2.17/${pair#*:}-ud-test.conllu" \
    || { rm -f "$file"; echo "failed: $pair" >&2; }
done
ls -l reference/ud-2.17
