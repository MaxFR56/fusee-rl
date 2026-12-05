#!/usr/bin/env python3
"""Campagne hacheur de freinage (01/11) : compare des réglages du hacheur sur la même série de baisses de gaz.
Usage : campagne_hacheur.py ondulation | strategies [S1 S2 ...] | analyser <fichier.csv> ..."""
import sys, os, time, csv, glob, statistics as st
import serial
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moteur

RES = moteur.RES
# hc<V_ON>,<V_OFF>,<V_SECU>,<H_MIN_MS>,<FF_MS>,<FF_DPM>
STRATEGIES = {
    "S1_reactif":        "hc12.5,12.2,13.5,15,0,100;hr0",
    "S2_reactif_min40":  "hc12.5,12.2,13.5,40,0,100;hr0",
    "S3_anticipe20":     "hc12.5,12.2,13.5,15,20,100;hr0",
    "S4_anticipe40":     "hc12.5,12.2,13.5,15,40,100;hr0",
    "S5_anticipe40_123": "hc12.3,12.1,13.5,15,40,100;hr0",
    "R25_rampe_reactif": "hc12.5,12.2,13.5,15,0,100;hr25",   # hr = rampe de descente (pour mille par ms)
    "R15_rampe_reactif": "hc12.5,12.2,13.5,15,0,100;hr15",
}
BAISSES = [(250, 0), (500, 0), (750, 0), (1000, 0), (750, 250), (500, 200), (1000, 500)]


def regler(cmd):
    s = serial.Serial(moteur.PORT, 115200, timeout=0.3)
    s.write((cmd.replace(";", "\n") + "\nh?\n").encode()); time.sleep(0.6)
    r = [l for l in s.read(20000).decode(errors="replace").splitlines() if l.startswith("#hacheur")]
    s.close()
    return r[-1] if r else "?"


def plan_baisses(rep=2):
    p = []
    for a, b in BAISSES:
        for _ in range(rep):
            p += [(a, 1.2), (b, 1.5)] + ([(0, 1.0)] if b else [])
    return p


def dernier(nom):
    return sorted(glob.glob(os.path.join(RES, f"*_{nom}.csv")))[-1]


def analyser(f):
    d = [x for x in csv.DictReader(open(f)) if x["vbus_max"] and x["vbus_moy"] and x["t_esp_s"]]
    h = []
    fh = f[:-4] + "_hach.csv"
    if os.path.exists(fh):
        h = [(float(x["t_esp_s"]), int(x["on"])) for x in csv.DictReader(open(fh))]
    out = []
    for i in range(1, len(d)):
        a, b = int(d[i - 1]["gaz_pm"]), int(d[i]["gaz_pm"])
        if b < a:
            t0 = float(d[i]["t_esp_s"])
            w = [x for x in d[i - 1:] if float(x["t_esp_s"]) <= t0 + 0.3]
            vmax = max(float(x["vbus_max"]) for x in w)
            vmoy = max(float(x["vbus_moy"]) for x in w)
            vmin = min(float(x["vbus_moy"]) for x in w)
            n123 = sum(1 for x in w if float(x["vbus_moy"]) > 12.3)
            t_on, n_on, deb = 0.0, 0, None
            for t, on in h:
                if t0 - 0.05 <= t <= t0 + 0.6:
                    if on: deb = t; n_on += 1
                    elif deb is not None: t_on += t - deb; deb = None
            out.append(dict(de=a, a=b, pic=vmax, moy_max=vmoy, creux=vmin, lignes_123=n123, on_ms=round(t_on * 1000), n_on=n_on))
    return out


def resume(nom, lignes):
    print(f"\n== {nom}")
    print(" baisse        pic V   moy max  creux  >12,3(×12,5ms)  ON ms (n)")
    for (a, b) in BAISSES:
        r = [x for x in lignes if x["de"] == a and x["a"] == b]
        if r:
            print(f" {a/10:4.0f}→{b/10:<4.0f} %  {max(x['pic'] for x in r):6.2f}  {max(x['moy_max'] for x in r):7.2f}  {min(x['creux'] for x in r):6.2f}"
                  f"  {max(x['lignes_123'] for x in r):6d}         {st.mean(x['on_ms'] for x in r):4.0f} ({st.mean(x['n_on'] for x in r):.1f})")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "ondulation":
        print(regler(STRATEGIES["S1_reactif"]))
        moteur.lancer([(pm, 1.0) for pm in range(100, 1001, 100)], "ondulation_escalier")
        f = dernier("ondulation_escalier")
        d = list(csv.DictReader(open(f)))
        print("\ngaz %  bus moy  bus max (marche, sans freinage)")
        for pm in range(100, 1001, 100):
            r = [x for x in d if int(x["gaz_pm"]) == pm]
            if r:
                print(f"{pm/10:5.0f}  {st.mean(float(x['vbus_moy']) for x in r):6.2f}  {max(float(x['vbus_max']) for x in r):6.2f}")
        resume("ondulation (baisse finale)", analyser(f))
    elif cmd == "strategies":
        noms = sys.argv[2:] or list(STRATEGIES)
        bilan = []
        for k, nom in enumerate(noms):
            if k: time.sleep(20)                       # refroidissement moteur / résistance
            print(regler(STRATEGIES[nom]))
            moteur.lancer(plan_baisses(), "hacheur_" + nom)
            l = analyser(dernier("hacheur_" + nom))
            resume(nom, l)
            bilan += [dict(strategie=nom, **x) for x in l]
        print(regler(STRATEGIES["S1_reactif"]))         # retour au réglage de référence
        fo = os.path.join(RES, time.strftime("%Y%m%d_%H%M%S_") + "campagne_hacheur_bilan.csv")
        with open(fo, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(bilan[0])); w.writeheader(); w.writerows(bilan)
        print("bilan :", fo)
    elif cmd == "analyser":
        for f in sys.argv[2:]:
            resume(os.path.basename(f), analyser(f))
