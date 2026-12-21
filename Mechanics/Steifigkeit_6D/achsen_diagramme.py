"""Kraft/Weg- und Moment/Winkel-Kennlinien der Doppel-Spiralfeder, mit Anschlägen.  python achsen_diagramme.py <png>"""
import sys, math, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import flex
from flex import spiral_plate

E_PLA = 3500.0                          # MPa, PLA (gedruckt); flex rechnet mit PETG 2000 -> skalieren
SCALE = E_PLA / flex.E_                 # Steifigkeit linear in E (G im gleichen Verhältnis)

def K(sweep, w, t, H):
    ref = (0, 0, H + 10)
    return (spiral_plate(6, 25, 3, sweep, w, t, 0, 30, ref) + spiral_plate(6, 25, 3, sweep, w, t, H, 30, ref)) * SCALE

V = [('jetzt: 270°, Arm 2,0×2,0, Abstand 20', K(270, 2.0, 2.0, 20), '#c62828'),
     ('V4d: 270°, Arm 1,6×2,4, Abstand 24', K(270, 1.6, 2.4, 24), '#1565c0'),
     ('V4e: 360°, Arm 1,7×3,0, Abstand 24', K(360, 1.7, 3.0, 24), '#2e7d32')]
GAP = 6.0                                # Luft Knopf über oberer Scheibe
TILT_STOP = math.degrees(math.atan(GAP / 25.0))
axes = [('X', 'mm', None, 'kein fester Anschlag\n(Spiralarme berühren sich\nerst bei ca. 6 mm)'),
        ('Y', 'mm', None, 'wie X'),
        ('Z', 'mm', GAP, f'Drücken: Knopf setzt nach {GAP:.0f} mm\nauf der oberen Scheibe auf\nZiehen: kein Anschlag'),
        ('Roll', '°', TILT_STOP, f'Knopfrand (R25) setzt nach\nca. {TILT_STOP:.0f}° auf der oberen Scheibe auf'),
        ('Pitch', '°', TILT_STOP, 'wie Roll'),
        ('Yaw', '°', None, 'kein Anschlag')]
fig, axs = plt.subplots(2, 3, figsize=(15, 8.5))
for i, (ax, (name, unit, stop, note)) in enumerate(zip(axs.flat, axes)):
    xmax = 8 if unit == 'mm' else 20
    for lab, Kt, c in V:
        C = np.linalg.inv(Kt); k = 1 / C[i, i]
        x = np.linspace(-xmax, xmax, 200)
        y = k * x if unit == 'mm' else k * np.radians(x)
        if stop is not None:
            lim = stop
            if name == 'Z':      # Anschlag nur beim Drücken (negativ)
                m = x >= -lim
            else:
                m = np.abs(x) <= lim
            ax.plot(x[m], y[m], color=c, lw=2, label=lab)
            for s in ([-lim] if name == 'Z' else [-lim, lim]):
                ys = k * s if unit == 'mm' else k * math.radians(s)
                ax.plot([s, s], [ys, ys*3 if ys != 0 else 1], color=c, lw=2, ls=':')
        else:
            ax.plot(x, y, color=c, lw=2, label=lab)
        kk = k if unit == 'mm' else k * math.pi / 180
        ax.text(0.02, 0.97 - 0.09*V.index((lab, Kt, c)), f'{kk:.2f} N/mm' if unit == 'mm' else f'{kk:.1f} Nmm/°', transform=ax.transAxes, color=c, va='top', fontsize=9)
    if stop is not None:
        for s in ([-stop] if name == 'Z' else [-stop, stop]):
            ax.axvline(s, color='k', lw=1, ls='--')
    ax.axhline(0, color='#999', lw=.6); ax.axvline(0, color='#999', lw=.6)
    ax.set_xlim(-xmax, xmax)
    ax.set_title(f'{name}  ({"Kraft über Weg" if unit=="mm" else "Moment über Winkel"})', fontsize=11)
    ax.set_xlabel(f'Weg [mm]' if unit == 'mm' else 'Winkel [°]'); ax.set_ylabel('Kraft [N]' if unit == 'mm' else 'Moment [Nmm]')
    ax.text(0.98, 0.03, note, transform=ax.transAxes, ha='right', va='bottom', fontsize=8.5, bbox=dict(fc='white', ec='#ccc'))
    ax.grid(alpha=.3)
    if name in ('Z', 'Roll', 'Pitch'):
        lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi)
axs[0, 0].legend(loc='upper left', bbox_to_anchor=(0, 0.72), fontsize=8.5, frameon=False)
fig.suptitle('Galaxy6D Doppel-Spiralfeder: gerechnete Kennlinien (Balkenmodell, PLA E = 3,5 GPa, linear). '
             'Gedruckte Teile können ±30 % abweichen. Gestrichelt: Anschlag.', fontsize=11)
plt.tight_layout(rect=(0, 0, 1, 0.95))
plt.savefig(sys.argv[1] if len(sys.argv) > 1 else 'achsen_diagramme.png', dpi=95)
for lab, Kt, c in V:
    C = np.linalg.inv(Kt); print(lab, [round(1/C[i, i], 3) if i < 3 else round(1/C[i, i]*math.pi/180, 2) for i in range(6)])
