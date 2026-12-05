#!/usr/bin/env python3
"""Pilotage du banc de poussée (ESP32-S3 + firmware banc_moteur, RD6012W par rd_serveur).

Usage (venv : $PENDULE_RL/banc/venv/bin/python moteur.py ...) :
  etat                              ESP32, jauge, RD6012W
  tare                              tare de la jauge (moteur arrêté)
  palier PM DUREE [--nom N]         un palier de gaz (pour mille)
  escalier MAX PAS DUREE [--nom N]  0 -> MAX -> 0 par pas de PAS (pour mille), DUREE s par palier
  echelon A B DA DB [--rep R]       A pendant DA s, B pendant DB s, R fois, puis 0
Sorties : resultats/AAAAMMJJ_HHMMSS_<nom>.csv (t_s, gaz_pm, g) et _rd.csv (t_s, V, A).
Sécurité : plafond firmware MAX_PM (200 = 20 %) ; chien de garde 0,5 s ; arrêt garanti en sortie."""
import argparse
import csv
import os
import re
import statistics as st
import subprocess
import sys
import threading
import time
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)

import serial

PORT = "/dev/ttyACM0"
RD = os.path.join(PENDULE_RL, "banc/riden/rd")
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultats")
MAX_PM = 900  # doit égaler MAX_PM du firmware (90 % depuis le 02/11, limite de la LRS-100-12)
VA, VB = 5.042, 0.074  # tension bus = VA * V_pin + VB (FZ0430, étalonnage 01/11 ; ancien pont : 5.85, 0.52)


def rd_etat():
    r = subprocess.run([RD, "etat"], capture_output=True, text=True, timeout=10).stdout
    m = re.search(r"sortie (ON|OFF).*?([\d.]+) V\s+([\d.]+) A", r)
    return (m.group(1), float(m.group(2)), float(m.group(3))) if m else None


class Banc:
    def __init__(self):
        self.s = serial.Serial(PORT, 115200, timeout=0.02)
        self.gaz = 0
        self.lignes = []
        self.rd = []
        self.hach = []     # hacheur : (t_s hôte, t_esp_s, on, V) et messages « #hacheur »
        self.tlm = []      # télémétrie AM32 : (t_s hôte, t_esp_s, eRPM, V, A, °C)
        self.t0 = time.time()
        self.fin = False

    def lire(self):
        b = self.s.read(8192).decode(errors="replace")
        for l in b.splitlines():
            if l.startswith("#H,"):
                q = l.split(",")
                try:
                    self.hach.append((time.time() - self.t0, int(q[1]) / 1000, int(q[2]), float(q[3])))
                except (ValueError, IndexError):
                    pass
                continue
            if l.startswith("#hacheur"):
                print(l)
                continue
            if l.startswith("#T,"):
                q = l.split(",")
                try:
                    self.tlm.append((time.time() - self.t0, int(q[1]) / 1000, int(q[2]), float(q[3]), float(q[4]), int(q[5])))
                except (ValueError, IndexError):
                    pass
                continue
            p = l.split(",")
            if len(p) in (3, 5):
                try:
                    vb = tuple(round(VA * int(x) / 1000 + VB, 2) for x in p[3:5]) if len(p) == 5 else (None, None)
                    self.lignes.append((time.time() - self.t0, int(p[1]), float(p[2]), int(p[0]) / 1000) + vb)
                except ValueError:
                    pass

    def envoyer(self, c):
        self.s.write((c + "\n").encode())

    def tenir(self, pm, duree):
        pm = max(0, min(int(pm), MAX_PM))
        t = time.time()
        while time.time() - t < duree:
            self.envoyer(f"g{pm}")
            self.lire()
            time.sleep(0.05)

    def stop(self):
        for _ in range(5):
            self.envoyer("s")
            time.sleep(0.02)

    def suivi_rd(self):
        while not self.fin:
            try:
                e = rd_etat()
                if e:
                    self.rd.append((time.time() - self.t0, e[1], e[2]))
            except Exception:
                pass
            time.sleep(0.3)


def tare(sps=None):
    s = serial.Serial(PORT, 115200, timeout=0.05)
    if sps:
        s.write(f"r{sps}\n".encode())
        time.sleep(1.5)
    s.write(b"t\n")
    time.sleep(1.2)


def resume(lignes, plan):
    """Moyenne de la 2e moitié de chaque palier."""
    out = []
    for pm, a, b in plan:
        m = (a + b) / 2
        g = [x[2] for x in lignes if m <= x[0] <= b and x[1] == pm]
        if g:
            out.append((pm, a, b, st.mean(g), st.pstdev(g), len(g)))
    return out


LRS = os.environ.get("ALIM") == "lrs"   # ALIM=lrs : bus sur la LRS-100-12 (pas de RD : ni pilotage ni courant)


def lancer(plan_pm, nom, sps=80):
    if not LRS:
        e = rd_etat()
        if not e or e[0] != "ON" or not 11.0 < e[1] < 13.0:
            sys.exit(f"RD6012W pas prête : {e} (sortie ON à 12 V attendue)")
    tare(sps)
    bc = Banc()
    th = threading.Thread(target=bc.suivi_rd if not LRS else (lambda: None), daemon=True)
    th.start()
    plan = []
    try:
        bc.tenir(0, 1.0)
        for pm, d in plan_pm:
            a = time.time() - bc.t0
            bc.tenir(pm, d)
            plan.append((min(pm, MAX_PM), a, time.time() - bc.t0))
    finally:
        bc.stop()
    t = time.time()
    while time.time() - t < 1.5:
        bc.envoyer("p")
        bc.lire()
        time.sleep(0.05)
    bc.fin = True
    th.join(timeout=3)
    os.makedirs(RES, exist_ok=True)
    base = os.path.join(RES, time.strftime("%Y%m%d_%H%M%S_") + nom)
    with open(base + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "gaz_pm", "g", "t_esp_s", "vbus_moy", "vbus_max"])
        w.writerows([(round(x[0], 3),) + tuple(x[1:]) for x in bc.lignes])
    with open(base + "_rd.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "V", "A"])
        w.writerows([(round(a, 2), b, c) for a, b, c in bc.rd])
    if bc.tlm:
        with open(base + "_tlm.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "t_esp_s", "erpm", "V", "A", "temp_C"])
            w.writerows([(round(x[0], 3),) + tuple(x[1:]) for x in bc.tlm])
    if bc.hach:
        with open(base + "_hach.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "t_esp_s", "on", "V"])
            w.writerows([(round(x[0], 3),) + tuple(x[1:]) for x in bc.hach])
    on = [x for x in bc.hach if x[2] == 1]
    t_on = sum(b[1] - a[1] for a, b in zip(bc.hach, bc.hach[1:]) if a[2] == 1 and b[2] == 0)
    print(f"hacheur : {len(on)} mises en marche, {t_on * 1000:.0f} ms ON au total" + (f", plus longue {max(b[1] - a[1] for a, b in zip(bc.hach, bc.hach[1:]) if a[2] == 1 and b[2] == 0) * 1000:.0f} ms" if t_on else ""))
    print(f"fichiers : {base}.csv / _rd.csv" + (f" / _tlm.csv ({len(bc.tlm)} trames)" if bc.tlm else " (aucune télémétrie)"))
    print("gaz %  poussée g (2e moitié)  sd   courant A")
    for pm, a, b, m, sd, n in resume(bc.lignes, plan):
        i = [x[2] for x in bc.rd if (a + b) / 2 <= x[0] <= b]
        r = [x[2] for x in bc.tlm if (a + b) / 2 <= x[0] <= b]
        print(f"{pm / 10:5.1f}  {m:8.1f}  {sd:6.2f}  {st.mean(i) if i else float('nan'):6.3f}  eRPM {st.mean(r) if r else float('nan'):8.0f}")
    vm = [x for x in bc.lignes if x[5] is not None]
    if vm:
        top = max(vm, key=lambda x: x[5])
        print(f"tension bus max : {top[5]:.2f} V (à t = {top[0]:.2f} s, gaz {top[1] / 10:.0f} %)")
    z = [x[2] for x in bc.lignes[-60:] if x[1] == 0]
    if z:
        print(f"zéro final : {st.mean(z):.1f} g")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("etat")
    sp.add_parser("tare")
    p = sp.add_parser("palier"); p.add_argument("pm", type=int); p.add_argument("duree", type=float); p.add_argument("--nom", default="palier")
    p = sp.add_parser("escalier"); p.add_argument("max", type=int); p.add_argument("pas", type=int); p.add_argument("duree", type=float); p.add_argument("--nom", default="escalier")
    p = sp.add_parser("echelon"); p.add_argument("a", type=int); p.add_argument("b", type=int); p.add_argument("da", type=float); p.add_argument("db", type=float); p.add_argument("--rep", type=int, default=3); p.add_argument("--nom", default="echelon")
    for q in sp.choices.values():
        q.add_argument("--sps", type=int, default=80, help="cadence jauge (80 ou 320)")
    a = ap.parse_args()
    if a.cmd == "etat":
        print("RD6012W :", rd_etat())
        s = serial.Serial(PORT, 115200, timeout=0.05)
        t = time.time(); b = b""
        while time.time() - t < 1.0:
            s.write(b"p\n"); b += s.read(4096); time.sleep(0.05)
        g = [float(l.split(",")[2]) for l in b.decode(errors="replace").splitlines() if l.count(",") == 2]
        print(f"jauge : {len(g)} lectures/s, {st.mean(g):.1f} g" if g else "jauge : aucune lecture")
    elif a.cmd == "tare":
        tare(); print("tare faite")
    elif a.cmd == "palier":
        lancer([(a.pm, a.duree)], a.nom, a.sps)
    elif a.cmd == "escalier":
        up = list(range(a.pas, a.max + 1, a.pas))
        lancer([(pm, a.duree) for pm in up + up[-2::-1]], a.nom, a.sps)
    elif a.cmd == "echelon":
        lancer([(x, d) for _ in range(a.rep) for x, d in ((a.a, a.da), (a.b, a.db))], a.nom, a.sps)


if __name__ == "__main__":
    main()
