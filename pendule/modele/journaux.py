"""Lecture des journaux du banc (donnees/*.log) → dict de tableaux numpy, avec cache npz.
Lignes « t_hôte #X,... » :
  #C,us,pas,gaz_esc‰,bus_V,?            500 Hz (codeur 2400 pas/tour)
  #S,us,pos,vit,charge,mA,volt,temp,..   100 Hz (servo, 4096 pas/tour)
  #L,mode,α,α̇,φ,φ̇,E,φ_cmd,gaz‰          100 Hz (décision)
  #T,phase,z,ż,d,net,t_coupe,n_imp       tête seule (controleur_garage2)
  #N,...                                 NMPC     #K,...  consigne     #H,us,état,V  hacheur
"""
import glob, os, numpy as np
D = os.path.dirname(os.path.abspath(__file__))
DONNEES = os.path.join(D, "donnees")
CACHE = os.path.join(D, "cache")
QA = 2 * np.pi / 2400


def fichiers(motif="*"):
    return sorted(glob.glob(os.path.join(DONNEES, motif + ".log")))


def nom_court(f):
    b = os.path.basename(f)[:-4]
    return b.split("_", 2)[2] if b.count("_") >= 2 else b


def _parse(f):
    C, S, L, T, K, N, H, ev, Lm, Tph = [], [], [], [], [], [], [], [], [], []
    entete = ""
    for ln in open(f, errors="replace"):
        if ln.startswith("# swingup") or ln.startswith("# "):
            entete += ln
            continue
        sp = ln.split(" ", 1)
        if len(sp) < 2:
            continue
        try:
            t = float(sp[0])
        except ValueError:
            continue
        x = sp[1].strip()
        try:
            if x.startswith("#C,"):
                c = x.split(","); C.append((t, int(c[1]), int(c[2]), int(c[3]), float(c[4])))
            elif x.startswith("#S,"):
                c = x.split(","); S.append((t, int(c[1]), int(c[2]), int(c[3]), int(c[4]), int(c[5])))
            elif x.startswith("#L,"):
                c = x.split(","); L.append((t,) + tuple(float(v) for v in c[2:10])); Lm.append(c[1])
            elif x.startswith("#T,"):
                c = x.split(","); T.append((t,) + tuple(float(v) for v in c[2:8])); Tph.append(c[1])
            elif x.startswith("#K,"):
                c = x.split(","); K.append((t,) + tuple(float(v) for v in c[1:]))
            elif x.startswith("#N,"):
                c = x.split(",")
                vals = []
                for v in c[1:]:
                    try: vals.append(float(v))
                    except ValueError: vals.append(np.nan)
                N.append((t,) + tuple(vals))
            elif x.startswith("#H,"):
                c = x.split(","); H.append((t, int(c[1]), int(c[2]), float(c[3])))
            elif x.startswith("#") and not x.startswith(("#A,", "#servo", "#P,")):
                ev.append((t, x))
        except (ValueError, IndexError):
            pass
    d = dict(nom=nom_court(f), entete=entete)
    def arr(z, w=None):
        if not z: return np.zeros((0, w or 1))
        if w: z = [r[:w] + (np.nan,) * (w - len(r)) if len(r) < w else r[:w] for r in z]
        return np.array(z, float)
    d["C"] = arr(C); d["S"] = arr(S); d["L"] = arr(L, 9); d["Lmode"] = np.array(Lm)
    d["T"] = arr(T, 7); d["Tph"] = np.array(Tph); d["K"] = arr(K, max([len(r) for r in K], default=1))
    d["N"] = arr(N, max([len(r) for r in N], default=1)); d["H"] = arr(H)
    d["ev_t"] = np.array([e[0] for e in ev]); d["ev"] = np.array([e[1] for e in ev])
    return d


def lire(nom):
    """nom : chemin, nom de fichier ou suffixe d'essai (« tete2_pure »)."""
    if os.path.exists(nom):
        f = nom
    else:
        c = [g for g in fichiers() if nom_court(g) == nom] or fichiers("*" + nom)
        f = c[0]
    cf = os.path.join(CACHE, os.path.basename(f)[:-4] + ".npz")
    if os.path.exists(cf) and os.path.getmtime(cf) > os.path.getmtime(f):
        z = np.load(cf, allow_pickle=True)
        return {k: (z[k].item() if z[k].dtype == object and z[k].shape == () else z[k]) for k in z.files}
    d = _parse(f)
    np.savez(cf, **d)
    return d


def temps_codeur(d):
    """Temps hôte reconstruit pour chaque #C à partir de l'horloge us de l'ESP32 (ajustement linéaire robuste)."""
    C = d["C"]
    us = C[:, 1].astype(np.int64)
    us = np.unwrap(us.astype(float), period=2 ** 32)
    tu = (us - us[0]) * 1e-6
    # l'hôte reçoit avec un retard ≥ 0 : t_hôte = t0 + tu + retard → t0 = min(t_hôte − tu) (robuste : 1er centile)
    t0 = np.percentile(C[:, 0] - tu, 1.0)
    return t0 + tu


if __name__ == "__main__":
    import sys
    for f in fichiers(sys.argv[1] if len(sys.argv) > 1 else "*"):
        d = lire(f)
        print("%-28s C %6d S %5d L %5d T %5d K %4d N %5d H %4d ev %3d" % (d["nom"], len(d["C"]), len(d["S"]), len(d["L"]), len(d["T"]),
              len(d["K"]), len(d["N"]), len(d["H"]), len(d["ev"])))
