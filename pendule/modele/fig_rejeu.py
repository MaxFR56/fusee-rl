import os, json, numpy as np
import jax, jax.numpy as jnp
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import bras_id as B
SEG, info = B.construire(["tete2_pure", "tete2_hyb"]); S = B.to_j(SEG)
r = json.load(open("resultats/bras_id.json"))
th = {"ancien (tete_seule2)": r["nominal"], "recalé (rejeu)": r["recale"]}
sel = [0, 12, 20]
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for j, i in enumerate(sel):
    s = {k: v[i] for k, v in S.items()}
    t = np.asarray(s["IC"]) * B.H - B.AVANT; m = np.asarray(s["MC"]) > 0
    ax[j].plot(t[m], np.degrees(np.asarray(s["DC"])[m]), "k.", ms=2, label="codeur (banc)")
    for (nom, tt), c in zip(th.items(), ("C1", "C0")):
        tj = {k: jnp.float32(v) for k, v in tt.items()}
        x, ss, n = B.ajuster(tj, s)
        dl = np.asarray(B.simuler(tj, s, x))
        ax[j].plot(np.arange(len(dl)) * B.H - B.AVANT, np.degrees(dl), c=c, label="%s : %.3f° rms" % (nom, np.degrees(np.sqrt(float(ss) / float(n)))))
    ax[j].set_ylim(-13, 5); ax[j].set_xlim(-B.AVANT, min(t[m].max() + 0.2, 2.6)); ax[j].axvline(0, c="k", lw=.5)
    ax[j].set_title("%s, coupure à %.1f s (durée %.2f s)" % (info[i]["nom"], info[i]["tc"], info[i]["duree"]), fontsize=10)
    ax[j].set_xlabel("temps depuis la coupure (s)"); ax[j].set_ylabel("δ (°)"); ax[j].legend(fontsize=7); ax[j].grid(alpha=.3)
plt.tight_layout(); plt.savefig("figures/rejeu_coupures.png", dpi=90); print("ok")
