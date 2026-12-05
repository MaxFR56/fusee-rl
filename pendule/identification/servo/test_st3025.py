#!/usr/bin/env python3
"""
Banc de caracterisation du servo Waveshare ST3025 (protocole Feetech STS).

Ecrit AVANT reception du servo, a partir du SDK officiel verifie sur cette
machine (ftservo-python-sdk 2.0.0, Python 3.14, adresses de registres relevees
dans scservo_sdk).

Pourquoi ces tests : le seul chiffre du projet sans marge est la rapidite de la
tete. Le catalogue donne 0,117 s/60° (= 513 °/s) A VIDE, ce qui ne dit rien du
temps de reponse en petit signal -- c'est lui qui limite la stabilisation.
Aucun test independant du ST3025 n'existe publiquement (verifie 2026-09-09).

Installation :
    python3 -m venv $PENDULE_RL/banc/venv
    $PENDULE_RL/banc/venv/bin/pip install ftservo-python-sdk

Usage :
    python test_st3025.py scan
    python test_st3025.py dump      --id 1
    python test_st3025.py latency   --id 1
    python test_st3025.py step      --id 1 --amplitude 5
    python test_st3025.py slew      --id 1
    python test_st3025.py backlash  --id 1
    python test_st3025.py tune      --id 1 --deadband 0 --acc 255
"""

import argparse, statistics, sys, time

try:
    from scservo_sdk import PortHandler, sms_sts
except ImportError:
    sys.exit("SDK absent :  pip install ftservo-python-sdk")

DEG = 360.0 / 4096.0          # 0,087890625 ° par pas
CATALOGUE_DEG_S = 513.0       # 0,117 s/60° annonce

# Registres (releves dans scservo_sdk + table memoire Feetech STS)
R = {
    "Return Delay":          (7,  1),
    "Min Angle Limit":       (9,  2),
    "Max Angle Limit":       (11, 2),
    "P Coefficient":         (21, 1),
    "D Coefficient":         (22, 1),
    "I Coefficient":         (23, 1),
    "Min Startup Force":     (24, 2),
    "CW Dead Zone":          (26, 1),
    "CCW Dead Zone":         (27, 1),
    "Protection Current":    (28, 2),
    "Offset":                (31, 2),
    "Mode":                  (33, 1),
    "Torque Enable":         (40, 1),
    "Acceleration":          (41, 1),
    "Goal Position":         (42, 2),
    "Goal Speed":            (46, 2),
    "Present Position":      (56, 2),
    "Present Speed":         (58, 2),
    "Present Load":          (60, 2),
    "Present Voltage":       (62, 1),
    "Present Temperature":   (63, 1),
    "Moving":                (66, 1),
    "Present Current":       (69, 2),
}
TORQUE_ENABLE, ACC_REG = 40, 41


def connect(port, baud):
    ph = PortHandler(port)
    if not ph.openPort():
        sys.exit("ouverture impossible : %s" % port)
    if not ph.setBaudRate(baud):
        sys.exit("baudrate refuse : %d" % baud)
    return ph, sms_sts(ph)


def rd(sm, sid, name):
    addr, ln = R[name]
    v, ok, err = (sm.read1ByteTxRx(sid, addr) if ln == 1
                  else sm.read2ByteTxRx(sid, addr))
    return (v if ok == 0 else None)


# --------------------------------------------------------------------- tests
def cmd_scan(sm, a):
    print("balayage des ID 1..20 ...")
    trouve = False
    for sid in range(1, 21):
        model, ok, err = sm.ping(sid)
        if ok == 0:
            print("  ID %-3d present  (modele %d)" % (sid, model))
            trouve = True
    if not trouve:
        print("  aucun servo. Verifier alim 12 V, cablage TTL, baudrate.")


def cmd_dump(sm, a):
    print("%-22s %6s   %s" % ("registre", "valeur", "interpretation"))
    for name in R:
        v = rd(sm, a.id, name)
        if v is None:
            print("  %-20s   ----" % name); continue
        note = ""
        if name in ("Present Position", "Goal Position"):
            note = "%.2f °" % (v * DEG)
        elif name in ("CW Dead Zone", "CCW Dead Zone"):
            note = "%.3f ° <- METTRE A 0 pour le controle" % (v * DEG)
        elif name == "Present Voltage":
            note = "%.1f V" % (v / 10.0)
        elif name == "Present Temperature":
            note = "%d °C" % v
        elif name == "Acceleration":
            note = "0 = illimitee ; sinon BRIDE le servo"
        elif name == "Return Delay":
            note = "%d µs (x2) <- baisser a 0" % (v * 2)
        elif name == "Mode":
            note = {0: "position", 1: "vitesse", 2: "PWM", 3: "pas a pas"}.get(v, "?")
        print("  %-20s %6d   %s" % (name, v, note))


def cmd_latency(sm, a):
    """Cout d'un aller-retour sur le bus : entre dans le budget de la boucle."""
    dt = []
    for _ in range(a.n):
        t0 = time.perf_counter()
        sm.ReadPos(a.id)
        dt.append((time.perf_counter() - t0) * 1e3)
    dt.sort()
    print("aller-retour lecture position, %d echantillons :" % a.n)
    print("  median %.3f ms | moyenne %.3f ms | p95 %.3f ms | max %.3f ms"
          % (statistics.median(dt), statistics.fmean(dt),
             dt[int(0.95 * len(dt))], dt[-1]))
    print("  -> a 100 Hz (10 ms/pas), la lecture coute %.1f %% du budget"
          % (statistics.median(dt) / 10.0 * 100))


def cmd_step(sm, a):
    """LE test critique : temps de reponse en petit signal.

    Le catalogue ne donne que la vitesse a vide. En stabilisation on travaille
    en petit signal, ou c'est la boucle PID interne qui limite, pas la vitesse.
    """
    pas = int(round(a.amplitude / DEG))
    p0 = sm.ReadPos(a.id)[0]
    sm.write1ByteTxRx(a.id, TORQUE_ENABLE, 1)
    time.sleep(0.3)

    p0 = sm.ReadPos(a.id)[0]
    cible = p0 + pas
    print("echelon de %.2f ° (%d pas) : %d -> %d" % (a.amplitude, pas, p0, cible))

    ech = []
    t0 = time.perf_counter()
    sm.WritePosEx(a.id, cible, 0, 0)          # vitesse 0 = max, acc 0 = max
    while (t := time.perf_counter() - t0) < a.duree:
        p, ok, err = sm.ReadPos(a.id)
        if ok == 0:
            ech.append((t * 1e3, p))

    if len(ech) < 5:
        print("  pas assez d'echantillons"); return

    def at(frac):
        seuil = p0 + frac * pas
        for t, p in ech:
            if (p >= seuil) if pas > 0 else (p <= seuil):
                return t
        return None

    t10, t90, t63 = at(0.10), at(0.90), at(0.632)
    pfin = ech[-1][1]
    depass = (max(p for _, p in ech) - cible) if pas > 0 else (cible - min(p for _, p in ech))

    print("  %d echantillons en %.0f ms (%.0f Hz effectifs)"
          % (len(ech), ech[-1][0], len(ech) / (ech[-1][0] / 1e3)))
    print("  t10 %s | t90 %s | tau(63%%) %s"
          % (*(("%.1f ms" % v) if v else "n/a" for v in (t10, t90, t63)),))
    if t10 and t90:
        print("  temps de montee 10-90%% : %.1f ms  ->  bande passante ~%.1f Hz"
              % (t90 - t10, 0.35 / ((t90 - t10) / 1e3)))
    print("  depassement %.2f °  |  erreur finale %.3f °"
          % (max(depass, 0) * DEG, (pfin - cible) * DEG))
    print("\n  Rappel : le pendule a une frequence propre ~1,0 Hz.")
    print("  Il faut 5-10x, donc viser >= 5 Hz. Sous 3 Hz -> revoir le PID (reg 21/22/23).")

    if a.csv:
        with open(a.csv, "w") as f:
            f.write("t_ms,pos_counts,pos_deg\n")
            for t, p in ech:
                f.write("%.3f,%d,%.4f\n" % (t, p, (p - p0) * DEG))
        print("  -> %s" % a.csv)


def cmd_slew(sm, a):
    """Vitesse maximale reelle, a comparer aux 513 °/s du catalogue."""
    sm.write1ByteTxRx(a.id, TORQUE_ENABLE, 1)
    p0 = sm.ReadPos(a.id)[0]
    cible = p0 + int(round(a.amplitude / DEG))
    ech = []
    t0 = time.perf_counter()
    sm.WritePosEx(a.id, cible, 0, 0)
    while (t := time.perf_counter() - t0) < a.duree:
        p, ok, err = sm.ReadPos(a.id)
        if ok == 0:
            ech.append((t, p))

    vit = [abs(ech[i + 1][1] - ech[i][1]) * DEG / (ech[i + 1][0] - ech[i][0])
           for i in range(len(ech) - 1) if ech[i + 1][0] > ech[i][0]]
    vit.sort()
    if not vit:
        print("  pas de mouvement mesure"); return
    vmax = vit[int(0.95 * len(vit))]          # p95, robuste au bruit de quantification
    print("balayage de %.0f ° :" % a.amplitude)
    print("  vitesse max mesuree (p95) : %.0f °/s" % vmax)
    print("  catalogue                 : %.0f °/s" % CATALOGUE_DEG_S)
    print("  ecart                     : %+.0f %%" % ((vmax / CATALOGUE_DEG_S - 1) * 100))
    print("\n  Enveloppe pour phi = A.sin(2.pi.f.t), avec %.0f °/s :" % vmax)
    for amp in (5, 10, 15, 20, 30):
        print("     +/-%2d °  ->  f_max = %5.1f Hz" % (amp, vmax / (2 * 3.14159 * amp)))


def cmd_backlash(sm, a):
    """Jeu du reducteur, methode du papier open-source (PMC13087586).

    Couple actif, on pousse le levier a la main : le servo reste dans sa bande
    morte et l'ecart de codeur donne le jeu.
    Reference STS3215 : 0,62 ° a vide / 1,30 ° en charge.
    """
    sm.write1ByteTxRx(a.id, TORQUE_ENABLE, 1)
    time.sleep(0.5)
    print("Couple actif. Ne commande rien.")
    print("Pousser le levier a fond dans UN sens, maintenir, puis Entree.")
    input()
    p1 = statistics.median([sm.ReadPos(a.id)[0] for _ in range(30)])
    print("Maintenant a fond dans l'AUTRE sens, puis Entree.")
    input()
    p2 = statistics.median([sm.ReadPos(a.id)[0] for _ in range(30)])
    jeu = abs(p2 - p1) * DEG
    print("\n  jeu mesure : %.3f °  (%d pas)" % (jeu, abs(int(p2 - p1))))
    print("  a 20 mm de levier : %.3f mm" % (jeu * 3.14159 / 180 * 20))
    print("  reference STS3215 publiee : 0,62 ° a vide / 1,30 ° en charge")


def cmd_tune(sm, a):
    """Reglages a appliquer AVANT toute caracterisation.

    Les valeurs d'usine bridenT le servo : acceleration douce et bande morte
    non nulle. Les mesurer sans corriger revient a mesurer le reglage.
    """
    sm.unLockEprom(a.id)
    time.sleep(0.1)
    for name, addr, val in (("CW Dead Zone", 26, a.deadband),
                            ("CCW Dead Zone", 27, a.deadband),
                            ("Return Delay", 7, 0)):
        if val is not None:
            sm.write1ByteTxRx(a.id, addr, val)
            print("  %-16s <- %d" % (name, val))
    sm.LockEprom(a.id)
    if a.acc is not None:
        sm.write1ByteTxRx(a.id, ACC_REG, a.acc)
        print("  %-16s <- %d (0 = illimitee)" % ("Acceleration", a.acc))
    for name, addr, val in (("P", 21, a.p), ("D", 22, a.d), ("I", 23, a.i)):
        if val is not None:
            sm.unLockEprom(a.id); time.sleep(0.05)
            sm.write1ByteTxRx(a.id, addr, val)
            sm.LockEprom(a.id)
            print("  %-16s <- %d" % ("Coefficient " + name, val))
    print("\nRelance 'dump' pour verifier.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=1000000)
    ap.add_argument("--id", type=int, default=1)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("scan")
    sub.add_parser("dump")
    p = sub.add_parser("latency");  p.add_argument("--n", type=int, default=500)
    p = sub.add_parser("step")
    p.add_argument("--amplitude", type=float, default=5.0, help="degres")
    p.add_argument("--duree", type=float, default=1.0, help="secondes")
    p.add_argument("--csv")
    p = sub.add_parser("slew")
    p.add_argument("--amplitude", type=float, default=90.0)
    p.add_argument("--duree", type=float, default=1.5)
    sub.add_parser("backlash")
    p = sub.add_parser("tune")
    for f in ("deadband", "acc", "p", "d", "i"):
        p.add_argument("--" + f, type=int, default=None)

    a = ap.parse_args()
    ph, sm = connect(a.port, a.baud)
    try:
        globals()["cmd_" + a.cmd](sm, a)
    finally:
        ph.closePort()


if __name__ == "__main__":
    main()
