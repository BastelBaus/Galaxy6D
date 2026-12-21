import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages
P='/tmp/g6d_pdf/pages'; OUT='/mnt/project-files/elektronik/Galaxy6D_V4e_Uebersicht.pdf'
A4=(11.69,8.27)
def foot(fig): fig.text(.98,.008,'Galaxy6D V4e – Stand 21.12.2026, Branch claude/project-thread-ocnp6b',ha='right',fontsize=7,color='#888')
with PdfPages(OUT) as pdf:
    fig=plt.figure(figsize=A4); fig.text(.05,.9,'Galaxy6D V4e – Gesamtübersicht',fontsize=22,weight='bold')
    rows=[('1','Gesamtschnitt','vorne/hinten und durch Sensor/Antenne'),('2','Kabelweg Sensorplatine','Litzen innen bei 125°, kein Kanal in der Wand'),
          ('3','Sensorebene','Platine Ø58/Ø24, 3× GY-273 auf R20,8 bei 90/210/330°'),('4','Knopf','MPU GY-521, 3 Magnete Ø4×1,5 auf R22, Muttern für den Knauf'),
          ('5','Stapel (Explosion)','alle Ebenen mit Höhen'),('6','Alle Ebenen von oben','12 Draufsichten'),('7','Antenne','Draufsicht z 20 und Seitenschnitt 210°'),
          ('8','Kennlinien','Kraft/Weg und Moment/Winkel aller 6 Achsen mit Anschlägen'),('9','Knauf (Puck)','Montage des Pucks, von unten verschraubt'),
          ('10–13','Konzept Röhre','Schnitte, Draufsichten mit Gewindedeckel, Montage, Kennlinien')]
    y=.80
    for n,t,d in rows: fig.text(.07,y,n,fontsize=12,weight='bold'); fig.text(.13,y,t,fontsize=12,weight='bold'); fig.text(.40,y,d,fontsize=11); y-=.047
    fig.text(.07,.28,'Eckdaten',fontsize=12,weight='bold')
    fig.text(.07,.25,'Gehäuse Ø72,4, Höhe 82,5 (Knopf-Gerüst, ohne Knauf). Schrauben 3× M2,5×55 bei 30/150/270° (270° = vorne), USB-C hinten (90°).\n'
             'Eisenklotz Ø60×12 unten, Akku auf 120° gedreht, Antenne bei 172–248°. Doppel-Spiralfeder 360°, Arm 1,7×3,0, Abstand 24.\n'
             'Knopf 6 mm Weg nach unten, Kippen bis ca. 13°. Magnetfeld max. 7,2 G am Sensor (Bereich ±8 G). Kollisionsprüfung aller Teile: keine Überschneidungen.',
             fontsize=10,va='top',linespacing=1.6)
    foot(fig); pdf.savefig(fig); plt.close(fig)
    for i in range(1,7):
        im=mpimg.imread(f'{P}/p{i}.png'); h,w=im.shape[:2]
        fig=plt.figure(figsize=(w/110,h/110)); ax=fig.add_axes([0,0,1,1]); ax.imshow(im); ax.axis('off'); pdf.savefig(fig); plt.close(fig)
    for n,(t,sub,f) in enumerate([('7  Antenne','Folienantenne 40,5×20,3 in einer Nut der Innenwand bei 172–248°, z 16–36,3 (ragt 4,8 mm ins Oberteil). Abstand Akku 11,5, Klotz 2,0 mm.','/mnt/project-files/mechanik/antenne_schnitte.png'),
                         ('8  Kennlinien','Balkenmodell, PLA E = 3,5 GPa. Grün = aktueller Stand V4e. Gestrichelt: Anschläge (Druck 6 mm, Kippen ca. 13°).','/tmp/g6d_pdf/pages/kennlinien.png'),
                         ('9  Knauf (Puck)','Puck Ø61 auf dem Knopf-Gerüst, 3× M2,5×12 Messing von unten, Madenschraube M2 Messing bei 90° sichert das Gerüst auf dem Stift.','/mnt/project-files/mechanik/knauf/puck/puck_montage.png'),
                         ('10  Konzept Röhre: Schnitte','Außen nur Röhre Ø72,4 + Gewindedeckel; alles von unten eingeschoben und gegen den Kragen gespannt. XIAO neben dem Akku.','/tmp/g6d_pdf/pages/roehre_schnitte.png'),
                         ('11  Konzept Röhre: Draufsichten','Akku/XIAO-Ebene mit Antenne hinten links, untere Spirale mit Führungsrippen 0°/270°, Gewindedeckel von unten.','/tmp/g6d_pdf/pages/roehre_draufsichten.png'),
                         ('12  Konzept Röhre: Montage','Röhre kopfüber, Teile 2–11 einschieben, Deckel zuschrauben, umdrehen, Knopf und Puck von oben.','/tmp/g6d_pdf/pages/roehre_montage.png'),
                         ('13  Konzept Röhre: Kennlinien','Stift mit Flansch: Ziehen bis 2 mm nur obere Feder, dann Anschlag an der unteren Nabe.','/tmp/g6d_pdf/pages/kennlinien_roehre.png')]):
        fig=plt.figure(figsize=A4); fig.suptitle(t,fontsize=14,weight='bold',x=.02,ha='left',y=.985); fig.text(.02,.945,sub,fontsize=9,va='top')
        ax=fig.add_axes([.02,.03,.96,.88]); ax.imshow(mpimg.imread(f)); ax.axis('off'); foot(fig); pdf.savefig(fig); plt.close(fig)
print('ok')
