#!/bin/sh
# Erzeugt alle Bilder und Berechnungen frisch und baut das Übersichts-PDF.
#   sh Mechanics/Gesamtmodell_V4/doku/make_pdf.sh
set -e
D=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p /tmp/g6d_pdf/pages
export G6D_VARIANT=V4e
cd "$D" && python3 unterteil.py stl > /dev/null                       # Unterteil-STL (für Antennenschnitte)
cd "$D" && python3 antenne_schnitte.py                                # Antenne -> /mnt/project-files/mechanik/antenne_schnitte.png
cd "$D/../Steifigkeit_6D" && python3 achsen_diagramme.py /tmp/g6d_pdf/pages/kennlinien.png   # Federkennlinien
cd /tmp && python3 "$D/doku/bilder_v4e.py"                           # Schnitte, Draufsichten, Kollisionsprüfung
cd /tmp && python3 "$D/doku/kennlinien_roehre.py" /tmp/g6d_pdf/pages/kennlinien_roehre.png   # Kennlinien Röhre
cd /tmp && python3 "$D/doku/bilder_roehre.py" /tmp/g6d_pdf/pages/roehre             # Röhren-Konzept
cd /tmp && python3 "$D/gehaeuse_zylinder.py" /mnt/project-files/mechanik/roehre      # Röhre STL/STEP + Kollisionen
cd /tmp && python3 "$D/doku/pdf_v4e.py"
