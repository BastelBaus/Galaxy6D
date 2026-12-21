"""Kennlinien Röhren-Konzept (V4e-Federn, Stift mit Flansch): Z asymmetrisch mit Zug-Anschlag.  python kennlinien_roehre.py <png>"""
import os, sys, math, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'Steifigkeit_6D'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import flex
from flex import spiral_plate
os.environ.setdefault('G6D_VARIANT', 'V4e')
import gehaeuse_zylinder as gz
S = 3500.0 / flex.E_; H = 24; ref = (0, 0, H + 10)
up = spiral_plate(6, 25, 3, 360, 1.7, 3.0, H, 30, ref) * S
both = (spiral_plate(6, 25, 3, 360, 1.7, 3.0, 0, 30, ref) + up / S) * S if False else spiral_plate(6, 25, 3, 360, 1.7, 3.0, 0, 30, ref) * S + up
k = lambda K, i: 1 / np.linalg.inv(K)[i, i]
GAP = 6.0; PULL = gz.STEM_EXT; TILT = math.degrees(math.atan(GAP / 25.0))
fig, axs = plt.subplots(2, 3, figsize=(15, 8.5))
names = [('X', 'mm'), ('Y', 'mm'), ('Z', 'mm'), ('Roll', '°'), ('Pitch', '°'), ('Yaw', '°')]
for i, (ax, (n, u)) in enumerate(zip(axs.flat, names)):
    kb = k(both, i); xm = 8 if u == 'mm' else 20
    x = np.linspace(-xm, xm, 400); sc = (lambda v: v) if u == 'mm' else np.radians
    if n == 'Z':
        ku = k(up, i)
        y = np.where(x < 0, kb * x, np.where(x <= PULL, ku * x, ku * PULL + kb * (x - PULL)))
        m = x >= -GAP
        ax.plot(x[m], y[m], color='#2e7d32', lw=2)
        ax.axvline(-GAP, color='k', ls='--', lw=1); ax.axvline(PULL, color='#c62828', ls=':', lw=1)
        ax.text(.02, .97, f'Drücken {kb:.2f} N/mm (beide Federn)\nZiehen bis {PULL:.0f} mm: {ku:.2f} N/mm (nur oben)\ndanach Flansch an der unteren Nabe: {kb:.2f} N/mm',
                transform=ax.transAxes, va='top', fontsize=8.5, color='#2e7d32')
        ax.text(.98, .03, f'Anschlag Drücken {GAP:.0f} mm (Knopf auf Scheibe)\nZiehen: Flansch nach {PULL:.0f} mm, Stift bleibt in der Nabe', transform=ax.transAxes, ha='right', va='bottom', fontsize=8, bbox=dict(fc='w', ec='#ccc'))
    else:
        stop = TILT if n in ('Roll', 'Pitch') else None
        m = np.abs(x) <= stop if stop else np.ones_like(x, bool)
        ax.plot(x[m], kb * sc(x[m]), color='#2e7d32', lw=2)
        if stop:
            for s in (-stop, stop): ax.axvline(s, color='k', ls='--', lw=1)
        kk = kb if u == 'mm' else kb * math.pi / 180
        ax.text(.02, .97, f'{kk:.2f} N/mm' if u == 'mm' else f'{kk:.1f} Nmm/°', transform=ax.transAxes, va='top', fontsize=9, color='#2e7d32')
    ax.axhline(0, color='#999', lw=.6); ax.axvline(0, color='#999', lw=.6); ax.grid(alpha=.3); ax.set_xlim(-xm, xm)
    ax.set_title(f'{n} ({"Kraft über Weg" if u == "mm" else "Moment über Winkel"})'); ax.set_xlabel('Weg [mm]' if u == 'mm' else 'Winkel [°]'); ax.set_ylabel('Kraft [N]' if u == 'mm' else 'Moment [Nmm]')
fig.suptitle('Röhren-Konzept: Kennlinien (V4e-Federn 360°, Arm 1,7×3,0, Abstand 24; PLA E = 3,5 GPa, Balkenmodell, ±30 %). Gestrichelt: Anschlag.', fontsize=11)
plt.tight_layout(rect=(0, 0, 1, .95)); plt.savefig(sys.argv[1] if len(sys.argv) > 1 else 'kennlinien_roehre.png', dpi=95)
print('ok', round(k(both, 2), 2), round(k(up, 2), 2))
