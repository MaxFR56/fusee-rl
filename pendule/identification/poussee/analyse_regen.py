#!/usr/bin/env python3
"""Surtension de freinage (21/10) : pic de tension du bus après une baisse de gaz (échelons et rampes). Figure moteur-exp-regen-v1.png."""
import csv, glob, collections, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultats")
FIG = "sorties/figures/moteur-exp-regen-v1.png"
SAT = 18.5
def charge(motif):
    d = [x for x in csv.DictReader(open(sorted(glob.glob(os.path.join(RES, motif)))[-1])) if x["vbus_max"]]
    return [int(x["gaz_pm"]) for x in d], [float(x["t_esp_s"]) for x in d], [float(x["vbus_max"]) for x in d], d
pm, t, vm, d = charge("*regen_echelons.csv")
ech = collections.defaultdict(list)
i = 1
while i < len(pm):
    if pm[i] < pm[i - 1]:
        j = i
        while j < len(pm) and t[j] - t[i] < 0.4: j += 1
        ech[(pm[i - 1], pm[i])].append(max(vm[i:j]))
        i = j
    i += 1
pm2, t2, vm2, _ = charge("*regen_rampes.csv")
ramp = []
i = 1
while i < len(pm2):
    if pm2[i - 1] == 750 and pm2[i] < 750:
        j = i
        while j < len(pm2) and pm2[j] != 100: j += 1
        e = j
        while e < len(pm2) and t2[e] - t2[j] < 0.3: e += 1
        ramp.append(((t2[j] - t2[i]) * 1000, max(vm2[i:e]))); i = e
    i += 1
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
k = sorted(ech, key=lambda q: (q[0], q[1]))
for n, q in enumerate(k):
    for v in ech[q]:
        ax[0].plot(n, v, "^" if v >= SAT else "o", color="tab:red" if v >= SAT else "tab:blue")
ax[0].set_xticks(range(len(k))); ax[0].set_xticklabels([f"{a//10}→{b//10}" for a, b in k], rotation=45, fontsize=8)
ax[0].set_xlabel("échelon de gaz (%)"); ax[0].set_ylabel("pic de tension du bus (V)")
ax[0].set_title("Échelons de descente (▲ = mesure saturée, pic réel plus haut)")
x = [r[0] for r in ramp]; y = [r[1] for r in ramp]
ax[1].semilogx(x, y, "o-", color="tab:green"); ax[1].set_xlabel("durée de la rampe 75 → 10 % (ms)"); ax[1].set_ylabel("pic de tension du bus (V)")
ax[1].set_title("Descente en rampe")
for a in ax[:2]:
    for v, lab, c in ((12.6, "servo ST3025 max 12,6 V", "tab:orange"), (13.8, "OVP LRS-100-12 dès 13,8 V", "tab:red"), (SAT, "saturation de la mesure", "0.5")):
        a.axhline(v, ls="--", color=c, lw=1, label=lab)
    a.grid(alpha=.3); a.set_ylim(11.5, 19.5)
ax[1].legend(fontsize=8)
# trace temporelle d'un 75 -> 0
i0 = next(i for i in range(1, len(pm)) if pm[i - 1] == 750 and pm[i] == 0)
w = [i for i in range(len(pm)) if -0.1 < t[i] - t[i0] < 0.4]
a2 = ax[2]; a2.plot([(t[i] - t[i0]) * 1000 for i in w], [vm[i] for i in w], color="tab:red", label="tension du bus (max par 3 ms)")
a2.set_xlabel("temps après la commande 75 → 0 % (ms)"); a2.set_ylabel("V"); a2.grid(alpha=.3)
a3 = a2.twinx(); a3.plot([(t[i] - t[i0]) * 1000 for i in w], [float(d[i]["g"]) for i in w], color="tab:blue", alpha=.6, label="poussée (g)"); a3.set_ylabel("poussée (g)")
a2.set_title("Échelon 75 → 0 % : le freinage recharge le bus"); a2.legend(loc="upper right", fontsize=8)
fig.tight_layout(); fig.savefig(FIG, dpi=120)
for q in k: print(q, ech[q])
print(ramp)
