#!/bin/sh
# Baut den kompletten Röhren-Stand neu: Druckteile (STL/STEP), Kollisionen, Anschläge, Feder- und Sensorkennlinien, Gesamtdoku-PDF.
#   sh Mechanics/Gesamtmodell_V4/doku/make_doku_roehre.sh
set -e
D=$(cd "$(dirname "$0")/.." && pwd)
export G6D_VARIANT=V4e
cd /tmp && python3 "$D/oberteil.py" /mnt/project-files/mechanik/oberteil_v4/V4e O4_Knopf_Geruest     # Knopf-Gerüst (auch für V4e)
cd /tmp && python3 "$D/gehaeuse_zylinder.py" /mnt/project-files/mechanik/roehre                    # Röhre: STL je Druckteil + Gesamt-STEP
cd /tmp && python3 "$D/doku/doku_roehre.py" /mnt/project-files/mechanik/roehre/Galaxy6D_Roehre_Doku.pdf
