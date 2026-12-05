#!/usr/bin/env python3
"""Capture rapide (~8 kHz) du bus autour d'une baisse de gaz. Usage : capture_hacheur.py <hc...> <A_pm> <B_pm> <nom>
Écrit resultats/<date>_cap_<nom>.csv (t_ms depuis la baisse, V, on, gaz %, eRPM le plus proche)."""
import sys, time, serial, os, csv, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moteur
hc, A, B, nom = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
if not moteur.LRS:
    e = moteur.rd_etat()
    if not e or e[0] != "ON" or not 11 < e[1] < 13: sys.exit(f"RD pas prête {e}")
s = serial.Serial(moteur.PORT, 115200, timeout=0.02); buf = []
def lire():
    for l in s.read(65536).decode(errors="replace").splitlines(): buf.append(l)
def tenir(pm, d):
    t = time.time()
    while time.time() - t < d: s.write(f"g{pm}\n".encode()); lire(); time.sleep(0.05)
try:
    s.write((hc.replace(";", "\n") + "\nhx\n").encode()); tenir(0, 0.5); tenir(A // 2, 0.5); tenir(A, 1.5)   # palier intermédiaire : 0 -> 90 % d'un coup ne démarre pas (02/11)
    if B >= 0: tenir(B, 0.6)
    else:                                  # B < 0 : PC muet -> chien de garde de l'ESP32 (500 ms)
        t = time.time()
        while time.time() - t < 1.2: lire(); time.sleep(0.02)
        B = 0
finally:
    for _ in range(5): s.write(b"s\n"); time.sleep(0.02)
tenir(0, 0.5); s.write(b"hd\n")
t = time.time()
while time.time() - t < 8 and not any(l.startswith("#cap fin") or l.startswith("#cap vide") for l in buf[-5:]): lire()
X = [l.split(",") for l in buf if l.startswith("#X,")]
T = [l.split(",") for l in buf if l.startswith("#T,")]
if not X: sys.exit("pas de capture : " + str([l for l in buf if l.startswith("#cap")]))
rows = [(int(x[1]), moteur.VA * int(x[2]) / 1000 + moteur.VB, int(x[3]), int(x[4])) for x in X if len(x) == 5 and all(x[1:])]   # lignes tronquées possibles (TX non bloquant)
rows.sort()
i0 = next(i for i in range(1, len(rows) - 20) if all(rows[j][3] < A // 10 - 1 for j in range(i, i + 20)))   # début durable de la baisse (rampe comprise ; un échantillon isolé à 7 % vu le 01/11)
t0 = rows[i0][0]
tl = [(((int(x[1]) * 1000) % 2**32) / 1000, int(x[2])) for x in T if len(x) >= 3 and x[1] and x[2]]   # micros() reboucle toutes les 71,6 min
f = os.path.join(moteur.RES, time.strftime("%Y%m%d_%H%M%S_") + "cap_" + nom + ".csv")
with open(f, "w", newline="") as fo:
    w = csv.writer(fo); w.writerow(["t_ms", "V", "on", "gaz_pc", "erpm"])
    for t, v, on, g in rows:
        er = min(tl, key=lambda z: abs(z[0] - t / 1000))[1] if tl else ""
        w.writerow([round((t - t0) / 1000, 3), round(v, 3), on, g, er])
post = [r for r in rows if r[0] >= t0]
pk = max(post, key=lambda r: r[1])
print(f"{nom}: {len(rows)} éch., pic {pk[1]:.2f} V à {(pk[0]-t0)/1000:.2f} ms après la baisse ; "
      f"1er ON à {next(((r[0]-t0)/1000 for r in post if r[2]), float('nan')):.2f} ms ; fichier {f}")
