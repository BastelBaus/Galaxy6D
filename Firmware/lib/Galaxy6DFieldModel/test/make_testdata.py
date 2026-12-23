"""Testdaten für test_fieldmodel.cpp aus magnetsim (Dipolmodell, Erdfeld, Rauschen, Quantisierung).
Aufruf: python make_testdata.py <distAdd> <magD> <magH> <magR> > testdata.txt"""
import sys, itertools, numpy as np
sys.path.insert(0, '/mnt/project-files/elektronik/magnetsim'); import magnetsim as ms
dA, d, h, mR = (float(v) for v in (sys.argv[1:5] if len(sys.argv) > 4 else (0, 1.5, 1.0, 20)))
zS, zM = 49.39, 62.74 + 1.0 + d / 2 + dA
cfg = ms.merge(ms.DEFAULT, {"magnet": {"d": d, "h": h, "Br": 1.3}, "sensors": {"angles": [350, 90, 190], "R": 20.8, "z": zS},
    "magnets": {"angles": [90, 210, 330], "R": mR, "z": zM, "orient": "tangential", "flip": [1, 1, 1]}, "pivot": [0, 0, (17 + 53.24) / 2]})
fs = np.array([7, 7, 4, np.radians(9), np.radians(9), np.radians(10)])
mags, sens = ms.build_magnets(cfg), ms.ring_points(cfg["sensors"]); LSB = 3000.0
rng = np.random.default_rng(3); earth = np.tile([0.2, 0.0, -0.45], 3)
G = np.array([1.08, 0.95, 1.0, 0.92, 1.05, 1.1, 1.0, 0.97, 0.9]) if "gain" in sys.argv else np.ones(9)   # Sensor-Streuung
meas = lambda q: np.round(np.clip(G * (ms.readings(cfg, mags, sens, q * fs) + earth) + rng.normal(0, 0.002, 9), -8, 8) * LSB)
zero = np.mean([meas(np.zeros(6)) for _ in range(50)], axis=0)
# Trajektorien: Hauptachsen und Zweierkombinationen, je 21 Punkte hin und zurück (Warmstart wie im Betrieb)
s = np.r_[np.linspace(0, 1, 11), np.linspace(1, -1, 21), np.linspace(-1, 0, 11)]
T = []
for k in range(6):
    Q = np.zeros((len(s), 6)); Q[:, k] = s; T.append((f"a{k}", Q))
for i, j in itertools.combinations(range(6), 2):
    Q = np.zeros((len(s), 6)); Q[:, i] = s / np.sqrt(2); Q[:, j] = s / np.sqrt(2); T.append((f"c{i}{j}", Q))
# exakte Modellwerte (ohne Erdfeld/Rauschen) für den Modellvergleich
if "gain" in sys.argv: print("CHECK", *[0]*6, *[0]*9)
else: print("CHECK", *np.round(np.r_[0.3, -0.2, 0.5, 0.4, -0.6, 0.7], 3),
      *np.round((ms.readings(cfg, mags, sens, np.r_[0.3, -0.2, 0.5, 0.4, -0.6, 0.7] * fs) - ms.readings(cfg, mags, sens, np.zeros(6))) * LSB, 4))
print("CAL", 12)
for k in range(6):
    for sg in (1, -1):
        e = np.zeros(6); e[k] = sg * 0.9; print(*np.round(np.mean([meas(e) for _ in range(20)], axis=0) - zero, 2))
print("TRAJ", len(T))
for name, Q in T:
    print(name, len(Q))
    for q in Q: print(*np.round(q, 4), *np.round(meas(q) - zero, 1))
