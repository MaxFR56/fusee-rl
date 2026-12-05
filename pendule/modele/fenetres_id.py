"""Fenêtres courtes (1 s) en tenue moteur tournant : (δ0, δ̇0, d) ajustés par fenêtre avec le modèle recalé (servo + bras).
→ résidus (bruit d'accélération, vibrations du rotor), série d(t) (processus lent), dépendance au gaz et à la tête."""
import os, sys, json, numpy as np
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax, jax.numpy as jnp
import bras_id as B, rejeu_lib as R
NT = 100; PAS = 50
TH = json.load(open("resultats/bras_id.json"))["recale"]

def fenetres(noms, lim=12.0, avec_gaz=True):
    segs, info = [], []
    for nom in noms:
        P = R.prep(nom)
        dl = np.degrees(R.wrap(P["alpha"] - np.pi))
        for k0 in range(0, len(dl) - NT - 1, PAS):
            if np.all(np.abs(dl[k0:k0 + NT]) < lim):
                sg = R.segment(P, k0, k0 + NT)
                g = sg["gz_sub"]
                if avec_gaz and g.mean() < 0.02: continue
                segs.append(sg)
                info.append(dict(nom=nom, t=float(P["tL"][k0]), gaz=float(g.mean()), gaz_sd=float(g.std()),
                                 phi_m=float(np.mean(sg["phi"])), phi_sd=float(np.std(sg["phi"])), mode=str(P["mode"][k0])))
    return segs, info

if __name__ == "__main__":
    B.NT = NT
    noms = sys.argv[1:] or ["pf", "pf2", "pf_sure", "pf_sure2", "b50", "b50_s2", "banc50b", "banc50_s2", "pol50_long", "nmpc_tenue",
                            "tete2_pure", "tete2_hyb", "tete_hyb", "garage1", "garage2b", "suivi_s02", "pfc"]
    segs, info = fenetres(noms)
    S = B.to_j(R.empiler(segs, NT))
    print("%d fenêtres" % len(segs), flush=True)
    th = {k: jnp.array([v], jnp.float32) for k, v in TH.items()}
    out = []
    for i0 in range(0, len(segs), 512):
        Si = {k: v[i0:i0 + 512] for k, v in S.items()}
        x, ss, n = B.evaluer(th, Si)
        out.append((np.asarray(x[0]), np.asarray(ss[0]), np.asarray(n[0])))
    x = np.concatenate([o[0] for o in out]); ss = np.concatenate([o[1] for o in out]); n = np.concatenate([o[2] for o in out])
    for i, inf in enumerate(info):
        inf.update(d=float(x[i, 2]), v0=float(x[i, 1]), rms=float(np.degrees(np.sqrt(ss[i] / max(n[i], 1)))))
    json.dump(info, open("resultats/fenetres_id.json", "w"))
    import collections
    G = collections.defaultdict(list)
    for inf in info: G[inf["nom"]].append(inf)
    for nom, L in G.items():
        r = np.array([l["rms"] for l in L]); d = np.array([l["d"] for l in L]); g = np.array([l["gaz"] for l in L])
        print("%-12s n %3d gaz %.3f rms méd %.3f° p90 %.3f° | d moy %+.3f sd %.3f" % (nom, len(L), g.mean(), np.median(r), np.percentile(r, 90), d.mean(), d.std()))
