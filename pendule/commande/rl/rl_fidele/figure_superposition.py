"""Superposition essais réels (15/11) / prédictions nominales env_fidele (politiques actuelles et fidèles) → figures/superposition.png"""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)
D = PENDULE_RL + "/sim_fidele/donnees/"
def reel(f):
    L = [l.split() for l in open(D + f) if " #L," in l]
    t = np.array([float(x[0]) for x in L]); r = [x[1].split(",") for x in L]
    mode = np.array([x[1] for x in r]); a = np.array([float(x[2]) for x in r]); phi = np.array([float(x[4]) for x in r]); g = np.array([float(x[8]) / 1000 for x in r])
    tb = [float(l.split()[0]) for l in open(D + f) if "#BASCULE" in l]
    return t, mode, a, phi, g, (tb[0] if tb else None)
w = lambda x: np.degrees((x + np.pi) % (2 * np.pi) - np.pi)
fig, ax = plt.subplots(3, 2, figsize=(16, 10))
# montée + tenue : pf contre politique_final / politique_fidele
t, m, a, phi, g, _ = reel("20261115_110445_pf.log"); t0 = t[np.argmax(m == "pompe")]
P = {"prédiction politique_final (actuelle)": np.load("predictions/actuelle_final_montee.npz"), "prédiction politique_fidele": np.load("predictions/politique_fidele_montee.npz")}
ax[0, 0].plot(t - t0, w(a - np.pi), "k", lw=1.2, label="banc pf (politique_final)")
ax[1, 0].plot(t - t0, np.degrees(phi), "k", lw=1.2); ax[2, 0].plot(t - t0, 100 * g, "k", lw=1.2)
for (n, p), st in zip(P.items(), ("--", ":")):
    ax[0, 0].plot(p["t"], w(p["alpha"] - np.pi), st, label=n); ax[1, 0].plot(p["t"], np.degrees(p["phi"]), st); ax[2, 0].plot(p["t"], 100 * p["gaz"], st)
ax[0, 0].set_ylim(-20, 20); ax[0, 0].set_xlim(0, 15); ax[1, 0].set_xlim(0, 15); ax[2, 0].set_xlim(0, 15); ax[2, 0].set_ylim(0, 70)
ax[0, 0].set_ylabel("δ (°)"); ax[1, 0].set_ylabel("φ tête (°)"); ax[2, 0].set_ylabel("gaz (%)"); ax[2, 0].set_xlabel("t depuis la pompe (s)")
ax[0, 0].legend(fontsize=8); ax[0, 0].set_title("montée + tenue")
# suivi sinus 15° 0,4 Hz : suivi_s04 contre politique_suivi / politique_fidele_suivi (t = 0 à la bascule)
t, m, a, phi, g, tb = reel("20261115_120031_suivi_s04.log")
P = {"prédiction politique_suivi (actuelle)": np.load("predictions/actuelle_suivi_sinus04.npz"), "prédiction politique_fidele_suivi": np.load("predictions/politique_fidele_suivi_sinus04.npz")}
ref = lambda tt: 15 * np.sin(2 * np.pi * 0.4 * (tt - 3)) * ((tt >= 3) & (tt < 33))
ax[0, 1].plot(t - tb, ref(t - tb), color="0.6", lw=1, label="consigne"); ax[0, 1].plot(t - tb, w(a - np.pi), "k", lw=1.2, label="banc suivi_s04")
ax[1, 1].plot(t - tb, w(a - np.pi) - ref(t - tb), "k", lw=1); ax[2, 1].plot(t - tb, 100 * g, "k", lw=1)
for (n, p), st in zip(P.items(), ("--", ":")):
    ax[0, 1].plot(p["t"], w(p["alpha"] - np.pi), st, label=n); ax[1, 1].plot(p["t"], w(p["alpha"] - np.pi) - np.degrees(p["dref"]), st); ax[2, 1].plot(p["t"], 100 * p["gaz"], st)
for i in range(3): ax[i, 1].set_xlim(0, 28)
ax[0, 1].legend(fontsize=8); ax[0, 1].set_title("suivi sinus ±15° 0,4 Hz"); ax[1, 1].set_ylabel("écart au suivi (°)"); ax[1, 1].set_ylim(-5, 5)
ax[2, 1].set_xlabel("t depuis la bascule (s)")
for x in ax.flat: x.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("figures/superposition.png", dpi=75)
