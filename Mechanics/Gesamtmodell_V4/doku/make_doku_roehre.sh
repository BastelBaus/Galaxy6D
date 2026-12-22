#!/bin/sh
# Baut den kompletten Röhren-Stand neu: Druckteile (STL/STEP), Kollisionen, Anschläge, Feder- und Sensorkennlinien, Gesamtdoku-PDF.
#   sh Mechanics/Gesamtmodell_V4/doku/make_doku_roehre.sh            (Federsatz R8 -> mechanik/roehre)
#   G6D_FEDER=R9 sh Mechanics/Gesamtmodell_V4/doku/make_doku_roehre.sh  (Federsatz R9 -> mechanik/roehre_R9)
set -e
D=$(cd "$(dirname "$0")/.." && pwd)
export G6D_VARIANT=V4e
export G6D_FEDER=${G6D_FEDER:-R8}
OUT=/mnt/project-files/mechanik/roehre; [ "$G6D_FEDER" = "R8" ] || OUT=/mnt/project-files/mechanik/roehre_$G6D_FEDER
mkdir -p "$OUT"
cd /tmp && python3 "$D/oberteil.py" /mnt/project-files/mechanik/oberteil_v4/V4e O4_Knopf_Geruest     # Knopf-Gerüst (auch für V4e)
cd /tmp && python3 "$D/gehaeuse_zylinder.py" "$OUT"                                                # Röhre: STL je Druckteil + Gesamt-STEP
cd /tmp && python3 "$D/doku/doku_roehre.py" "$OUT/Galaxy6D_Roehre_Doku.pdf"
