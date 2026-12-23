import sys, json, math, pickle, numpy as np, trimesh
from trimesh.collision import CollisionManager
sys.path.insert(0,'/home/user/galaxy6d/Mechanics/Gesamtmodell_V5'); import gehaeuse_v5 as v
M, F = pickle.load(open('/tmp/w/stops_mesh.pkl', 'rb'))
ZC = (v.Z_SPR0 + v.Z_SPR1) / 2
fm = CollisionManager()
for n, m in F.items(): fm.add_object(n, m)
mm = CollisionManager()
for n, m in M.items(): mm.add_object(n, m)
def T(tx=0, ty=0, tz=0, rx=0, ry=0, rz=0):
    R = trimesh.transformations.euler_matrix(math.radians(rx), math.radians(ry), math.radians(rz), 'sxyz')
    A = trimesh.transformations.translation_matrix([0, 0, ZC]) @ R @ trimesh.transformations.translation_matrix([0, 0, -ZC])
    return trimesh.transformations.translation_matrix([tx, ty, tz]) @ A
def hit(pose):
    Tm = T(**pose)
    for n in M: mm.set_transform(n, Tm)
    c, names, data = mm.in_collision_other(fm, return_names=True, return_data=True)
    if not c: return None
    # tiefster Kontakt
    d = max(data, key=lambda x: x.depth)
    return dict(pair=sorted(names, key=lambda p: -1), point=[round(float(x), 2) for x in d.point], depth=round(float(d.depth), 3),
                pairs=sorted({tuple(p) for p in names}))
def limit(fn, hi, tol=0.05):
    """fn(s) -> pose dict; größtes s in [0,hi] ohne Kontakt (Bisektion). Rückgabe (s, Kontakt bei s+tol)"""
    if hit(fn(hi)) is None: return hi, None
    lo = 0.0
    if hit(fn(0)) is not None: return 0.0, hit(fn(0))
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if hit(fn(mid)) is None: lo = mid
        else: hi = mid
    return round(lo, 2), hit(fn(hi))
print('Ruhe', hit({}))
res = {}
for a in np.arange(0, 360, 22.5):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    res[f'schieben {a:.1f}°'] = limit(lambda d: dict(tx=d * c, ty=d * s), 12)
res['drücken'] = limit(lambda d: dict(tz=-d), 12)
res['ziehen'] = limit(lambda d: dict(tz=d), 10)
res['drehen +'] = limit(lambda d: dict(rz=d), 45, 0.2)
for a in np.arange(0, 360, 45):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    res[f'kippen Achse {a:.0f}°'] = limit(lambda d: dict(rx=d * c, ry=d * s), 25, 0.1)
for name, (val, h) in res.items(): print(name, val, h and (h['pairs'], h['point']), flush=True)
# Kippen abhängig von Verschiebung (Schieben in x bzw. y, Kippen um die dazu senkrechte und parallele Achse) und vom Drücken
comb = {}
for sh in (0, 2, 4, 6, 7):
    for ax in ('rx', 'ry'):
        for sg in (1, -1):
            comb[f'x{sh} {ax}{"+" if sg > 0 else "-"}'] = limit(lambda d: {'tx': sh, ax: sg * d}, 25, 0.1)
for dz in (-2, -4, -6, 2, 4):
    for sg in (1, -1):
        comb[f'z{dz:+d} rx{"+" if sg > 0 else "-"}'] = limit(lambda d: {'tz': dz, 'rx': sg * d}, 25, 0.1)
for name, (val, h) in comb.items(): print(name, val, h and (h['pairs'], h['point']), flush=True)
json.dump(dict(main={k: [vv, h] for k, (vv, h) in res.items()}, comb={k: [vv, h] for k, (vv, h) in comb.items()}, ZC=ZC),
          open('/mnt/project-files/mechanik/v5b/anschlaege.json', 'w'), indent=1, ensure_ascii=False, default=str)
