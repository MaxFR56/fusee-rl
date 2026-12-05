import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, journaux as J
d = J.lire("nmpc_montee"); L = d["L"]; N = d["N"]
fig, ax = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
m = (L[:, 0] > 22) & (L[:, 0] < 30)
t = L[m, 0]; dl = np.degrees((L[m, 1] - np.pi + np.pi) % (2 * np.pi) - np.pi)
ax[0].plot(t, dl); ax[0].set_ylabel("δ (°)"); ax[0].set_ylim(-60, 60)
ax[1].plot(t, L[m, 2]); ax[1].set_ylabel("α̇ (rad/s)")
ax[2].plot(t, np.degrees(L[m, 3]), label="φ"); ax[2].plot(t, np.degrees(L[m, 6]), label="φ cmd", lw=.7); ax[2].legend(); ax[2].set_ylabel("tête (°)")
ax[3].plot(t, L[m, 7] / 1000, label="gaz"); ax[3].plot(t, L[m, 5], label="E"); ax[3].legend()
for tt, e in zip(np.atleast_1d(d["ev_t"]), np.atleast_1d(d["ev"])):
    if ("BASCULE" in e or "SORTIE" in e) and 22 < tt < 30:
        for a in ax: a.axvline(tt, c="g" if "BAS" in e else "r", lw=.6)
for a in ax: a.grid(alpha=.3)
plt.tight_layout(); plt.savefig("figures/nmpc_montee_reel.png", dpi=70)
