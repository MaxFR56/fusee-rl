#!/usr/bin/env python3
"""Validation du firmware de production du banc (02/11). ALIM=lrs si le bus est sur la LRS-100-12.
Usage : valider_prod.py statique | moteur | tout
Chaque test affiche OK / ÉCHEC et un bilan est écrit dans resultats/<date>_validation_prod.txt."""
import sys, os, time, csv, glob, statistics as st
import serial
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moteur

VA, VB = moteur.VA, moteur.VB
BILAN = []


def verdict(nom, ok, detail):
    BILAN.append((nom, ok, detail))
    print(f"[{'OK' if ok else 'ÉCHEC'}] {nom} : {detail}")


def lire_port(s, duree):
    buf, t = b"", time.time()
    while time.time() - t < duree:
        buf += s.read(16384)
    return buf.decode(errors="replace").splitlines()


def statique():
    s = serial.Serial(moteur.PORT, 115200, timeout=0.02)
    s.write(b"h?\nk\n"); L = lire_port(s, 2.5)
    h = [l for l in L if l.startswith("#hacheur")]
    verdict("version et réglages", bool(h) and "prod v1" in h[-1] and "montee 5 descente 15" in h[-1] and "max 900" in h[-1] and "mode=1" in h[-1],
            h[-1].split("|")[2:5] if h else "pas de réponse")
    d = [l.split(",") for l in L if l.count(",") == 4 and not l.startswith("#")]
    v = [VA * int(x[3]) / 1000 + VB for x in d]
    verdict("jauge NAU7802", len(d) > 100 and not any("introuvable" in l for l in L), f"{len(d)} lignes en 2,5 s")
    verdict("tension du bus au repos", v and 11.7 <= st.mean(v) <= 12.3, f"{st.mean(v):.2f} V" if v else "?")
    t = [l for l in L if l.startswith("#tlm")]
    n = int(t[-1].split("ok=")[1].split()[0]) if t else 0
    verdict("télémétrie ESC", n > 0, f"{n} trames valides depuis le démarrage")
    # PC muet 2 s : la boucle ne doit pas se figer
    s.write(b"h?\n"); lire_port(s, 0.5); time.sleep(2.0)
    s.write(b"h?\n"); L = lire_port(s, 0.6)
    h = [l for l in L if l.startswith("#hacheur")]
    trou = int(h[-1].split("trou max ")[1].split()[0]) if h else 10**9
    kh = float(h[-1].split("boucle ")[1].split()[0]) if h else 0
    verdict("PC muet 2 s : boucle non figée", trou < 5000, f"trou max {trou} µs, {kh} kHz")
    # Impulsion hacheur 100 ms à l'arrêt : la résistance doit tirer le bus sans l'effondrer, puis retour au mode auto
    s.write(b"hp100\n"); L = lire_port(s, 0.5)
    H = [l.split(",") for l in L if l.startswith("#H,")]
    s.write(b"h1\nh?\n"); L2 = lire_port(s, 0.5)
    ok = len(H) >= 2 and H[0][2] == "1" and H[-1][2] == "0" and float(H[-1][3]) > 11.0
    verdict("impulsion hacheur 100 ms", ok and any("mode=1" in l for l in L2), f"{[(x[2], x[3]) for x in H]}, mode auto rétabli")
    s.close()


def coupure_stats(d, i):
    t0 = float(d[i]["t_esp_s"])
    w = [x for x in d[i - 1:] if float(x["t_esp_s"]) <= t0 + 0.3]
    return max(float(x["vbus_max"]) for x in w), max(float(x["vbus_moy"]) for x in w), min(float(x["vbus_moy"]) for x in w)


def essai_moteur():
    # 1) escalier 10-90 % puis commande 100 % (doit être plafonnée à 90 %), coupure finale
    plan = [(pm, 1.0) for pm in range(100, 1000, 100)]
    moteur.lancer(plan, "valid_escalier")
    f = sorted(glob.glob(os.path.join(moteur.RES, "*_valid_escalier.csv")))[-1]
    d = [x for x in csv.DictReader(open(f)) if x["vbus_moy"] and x["vbus_max"]]
    g90 = st.mean(float(x["g"]) for x in d if int(x["gaz_pm"]) == 900)
    vmin = min(float(x["vbus_moy"]) for x in d if int(x["gaz_pm"]) >= 100)
    time.sleep(10)
    # plafond du firmware : on lui envoie directement g1000 (moteur.py plafonne déjà côté PC)
    s = serial.Serial(moteur.PORT, 115200, timeout=0.02); L = []
    for pm in [500] * 16 + [1000] * 24:
        s.write(f"g{pm}\n".encode()); L += s.read(16384).decode(errors="replace").splitlines(); time.sleep(0.05)
    for _ in range(5): s.write(b"s\n"); time.sleep(0.02)
    L += lire_port(s, 1.5); s.close()
    D = [l.split(",") for l in L if l.count(",") == 4 and not l.startswith("#")]
    gz = [int(x[1]) for x in D if x[1].isdigit()]   # max sur tout l'essai : 900 si le plafond tient, 1000 sinon
    vm = min(VA * int(x[3]) / 1000 + VB for x in D if x[3].isdigit())
    verdict("plafond 90 % (commande g1000 envoyée)", gz and max(gz) == 900 and vm > 10.0, f"gaz appliqué max {max(gz) if gz else '?'} pour mille ; poussée à 90 % (escalier) {g90:.0f} g ; bus min {vm:.2f} V")
    verdict("LRS sans disjonction en marche", vmin > 10.0, f"bus moyen min {vmin:.2f} V")
    time.sleep(15)
    # 2) sauts brutaux et coupures (avec les rampes du firmware)
    plan = [(0, 0.8), (900, 1.5), (0, 1.5),            # 0 -> 90 % d'un coup (disjonctait sans rampe de montée)
            (500, 1.0), (900, 1.2), (0, 1.5),          # 50 -> 90 (disjonctait)
            (750, 1.2), (0, 1.5), (750, 1.2), (250, 1.2), (0, 1.0), (500, 1.2), (200, 1.2), (0, 1.0),
            (900, 1.2), (450, 1.2), (0, 1.5)]
    moteur.lancer(plan, "valid_sauts")
    f = sorted(glob.glob(os.path.join(moteur.RES, "*_valid_sauts.csv")))[-1]
    d = [x for x in csv.DictReader(open(f)) if x["vbus_moy"] and x["vbus_max"] and x["t_esp_s"]]
    pics, moys, creux = [], [], []
    for i in range(1, len(d)):
        a, b = int(d[i - 1]["gaz_pm"]), int(d[i]["gaz_pm"])
        if b < a:
            p, m, c = coupure_stats(d, i); pics.append((a, b, p)); moys.append(m); creux.append(c)
    marche = [float(x["vbus_moy"]) for x in d if int(x["gaz_pm"]) > 0]
    g90 = [float(x["g"]) for x in d if int(x["gaz_pm"]) == 900]
    verdict("sauts 0/50 -> 90 % sans disjonction", min(marche) > 9.5 and max(g90) > 450, f"bus moyen min {min(marche):.2f} V, poussée max à 90 % {max(g90):.0f} g")
    verdict("pics de freinage <= 13,6 V", max(p for _, _, p in pics) <= 13.6, ", ".join(f"{a/10:.0f}->{b/10:.0f} {p:.2f}" for a, b, p in pics))
    verdict("bus moyen au freinage <= 12,4 V", max(moys) <= 12.4, f"max {max(moys):.2f} V")
    time.sleep(15)
    # 3) chien de garde : PC muet à 75 %
    s = serial.Serial(moteur.PORT, 115200, timeout=0.02)
    moteur.tare()
    t = time.time()
    while time.time() - t < 1.5:
        s.write(b"g750\n"); s.read(16384); time.sleep(0.05)
    t_muet = time.time(); L = lire_port(s, 2.0)
    for _ in range(5): s.write(b"s\n"); time.sleep(0.02)
    T = [l.split(",") for l in L if l.startswith("#T,")]
    D = [l.split(",") for l in L if l.count(",") == 4 and not l.startswith("#")]
    if T and D:
        ms0 = int(D[0][0])                                   # ~ instant où le PC s'est tu (horloge ESP32)
        arret = next((int(x[1]) - ms0 for x in T if int(x[1]) > ms0 and int(x[2]) < 2000), None)
        vmax = max(VA * int(x[4]) / 1000 + VB for x in D)
        verdict("chien de garde (PC muet à 75 %)", arret is not None and arret < 1500 and vmax <= 13.6,
                f"moteur < 2000 eRPM {arret} ms après le silence, bus max {vmax:.2f} V")
    else:
        verdict("chien de garde (PC muet à 75 %)", False, "pas de données")
    s.close()


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "tout"
    if a in ("statique", "tout"): statique()
    if a in ("moteur", "tout"):
        if all(ok for _, ok, _ in BILAN): essai_moteur()
        else: print("tests statiques en échec : pas d'essai moteur")
    f = os.path.join(moteur.RES, time.strftime("%Y%m%d_%H%M%S_") + "validation_prod.txt")
    with open(f, "w") as fo:
        for n, ok, dt in BILAN: fo.write(f"[{'OK' if ok else 'ÉCHEC'}] {n} : {dt}\n")
    print(f"\n{sum(ok for _, ok, _ in BILAN)}/{len(BILAN)} OK — {f}")
