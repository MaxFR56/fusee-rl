"""Figures du rapport : (1) survie tête seule réel / ancien / fidèle ; (2) tenue des politiques (gaz) ; (3) variogramme de d."""
import os, sys, json, subprocess
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = os.path.dirname(os.path.abspath(__file__))
O = json.load(open(os.path.join(D, "resultats/obs_reelles.json")))
if len(sys.argv) > 1:          # sous-processus : simule et sauve les temps de tenue pour un modèle
    mod = sys.argv[1]
    if mod == "ancien": os.environ["ENV_FIDELE"] = "0"
    import chaine_fidele as CF
    kw = dict(eps=0.03, mult={"CJ": 0.75}) if mod == "ancien" else {}
    out = {}
    for proc in ("garage2", "garage"):
        r, o, t = CF.jouer(proc, False, n=2048, graine=11, **kw); out[proc] = t.tolist()
    json.dump(out, open(os.path.join(D, "resultats/survie_%s.json" % mod), "w"))
    sys.exit()
for m in ("ancien", "v1"):
    if not os.path.exists(os.path.join(D, "resultats/survie_%s.json" % m)):
        subprocess.run([sys.executable, __file__, m], check=True)
S = {m: json.load(open(os.path.join(D, "resultats/survie_%s.json" % m))) for m in ("ancien", "v1")}
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
for a, proc, titre in ((ax[0], "garage2", "LQR tête seule (controleur_garage2), moteur coupé"), (ax[1], "garage", "ancienne loi garage, moteur coupé")):
    tt = np.linspace(0, 6, 400)
    for m, c, lab in (("ancien", "C1", "simulation ancienne (tete_seule2)"), ("v1", "C0", "env_fidele v1")):
        t = np.array(S[m][proc]); a.plot(tt, [(t > x).mean() for x in tt], c=c, label=lab)
    r = np.sort(O["app"][proc + "_pur"] + O["val"][proc + "_pur"])
    a.step(np.r_[0, r], np.r_[1, 1 - np.arange(1, len(r) + 1) / len(r)], where="post", c="k", lw=2, label="banc (10 coupures)")
    a.set_xlabel("temps après la coupure (s)"); a.set_ylabel("part encore tenue"); a.set_title(titre, fontsize=10); a.grid(alpha=.3); a.legend(fontsize=8)
V = {m: json.load(open(os.path.join(D, "resultats/validation_%s.json" % m))) for m in ("ancien", "v1")}
noms = [("politique_final", "politique_final"), ("politique_final_sure", "final_sure"), ("gaz50", "banc_gaz50")]
for i, (k, lab) in enumerate(noms):
    for j, (m, c) in enumerate((("ancien", "C1"), ("v1", "C0"))):
        q = V[m][k]["gaz_q"]; x = i + (j - 0.5) * 0.25
        ax[2].errorbar([x], [100 * q[1]], yerr=[[100 * (q[1] - q[0])], [100 * (q[2] - q[1])]], fmt="o", c=c, capsize=4,
                       label=("simulation ancienne" if m == "ancien" else "env_fidele") if i == 0 else None)
    for r in V["v1"][k]["reel"]: ax[2].plot([i + 0.25], [100 * r["gaz"]], "k_", ms=14, mew=2, label="banc" if (i == 0 and r is V["v1"][k]["reel"][0]) else None)
ax[2].set_xticks(range(3)); ax[2].set_xticklabels([n[1] for n in noms]); ax[2].set_ylabel("gaz moyen en tenue (%)  [p10-p90]")
ax[2].set_title("tenue des politiques RL", fontsize=10); ax[2].grid(alpha=.3); ax[2].legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(D, "figures/validation.png"), dpi=90)
print("figures/validation.png")
