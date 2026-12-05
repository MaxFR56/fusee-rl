"""Comparaison ligne de base (SwingUpCapture) / politique PPO sur les mêmes tirages + figures du rapport.

Usage : python comparer.py resultats/RUN/params_meilleur.pkl [--consigne resultats/RUNC/params_meilleur.pkl]
Sorties : resultats/comparaison.json, figures/{montee,tenue,rattrapage,continu,apprentissage,consigne}.png, politique.npz
"""
import argparse, json, os, pickle
import numpy as np
import jax
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import env_jax as E, evaluation as V, lignes_base as L
from politique_numpy import exporter

ICI = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(ICI, "figures"); os.makedirs(FIG, exist_ok=True)
ap = argparse.ArgumentParser()
ap.add_argument("politique")
ap.add_argument("--consigne", default=None)
ap.add_argument("--courbes", nargs="*", default=[])   # dossiers de runs supplémentaires pour la figure d'apprentissage
a = ap.parse_args()

pa = pickle.load(open(a.politique, "rb"))
exporter(pa["acteur"], os.path.join(ICI, "politique.npz"))
base = (L.init_loi, L.swingup_capture)
pol = V.ctrl_politique({"acteur": pa["acteur"]})
ctrls = {"ligne de base": base, "PPO": pol}
R, T = {}, {}
for nom, c in ctrls.items():
    R[nom] = {}
    R[nom]["montee"], T[(nom, "montee")] = V.scen_montee(c, n=4096)
    R[nom]["montee_nominal"], T[(nom, "nominal")] = V.scen_montee(c, n=64, rando=0.0, bruit=0.0)
    for d in (0.05, 0.1, 0.2):
        r, t = V.scen_poussee(c, duree=d, n_par=512)
        R[nom][f"poussee_{int(d*1000)}ms"] = r
    R[nom]["continu_2Nm"], T[(nom, "continu")] = V.scen_continu(c, poussee_max=2.0)
    R[nom]["continu_3Nm"], _ = V.scen_continu(c, poussee_max=3.0)
    _, T[(nom, "poussee_ex")] = V.scen_poussee(c, amps=np.array([2.0]), n_par=8, duree=0.1)
    print(nom, json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if not isinstance(vv, list)})
                           for k, v in R[nom].items()}, ensure_ascii=False), flush=True)
if a.consigne:
    pc = pickle.load(open(a.consigne, "rb"))
    exporter(pc["acteur"], os.path.join(ICI, "politique_consigne.npz"))
    cc = V.ctrl_politique({"acteur": pc["acteur"]})
    R["PPO consigne"] = {}
    R["PPO consigne"]["consigne"], T[("PPO consigne", "consigne")] = V.scen_consigne(cc)
    R["PPO consigne"]["montee"], _ = V.scen_montee(cc, n=4096)
    r, _ = V.scen_poussee(cc, duree=0.1, n_par=512); R["PPO consigne"]["poussee_100ms"] = r
    print("consigne", R["PPO consigne"]["consigne"], R["PPO consigne"]["montee"], flush=True)
json.dump(R, open(os.path.join(ICI, "resultats", "comparaison.json"), "w"), indent=1, ensure_ascii=False)

deg = np.degrees
t_ax = lambda tr: np.arange(tr.shape[0]) * E.TS
coul = {"ligne de base": "C0", "PPO": "C3"}

# montée (départ en bas, paramètres randomisés : 8 tirages identiques pour les deux lois)
fig, ax = plt.subplots(3, 2, figsize=(14, 8), sharex=True)
for j, nom in enumerate(ctrls):
    tr = T[(nom, "montee")]; t = t_ax(tr)
    for i in range(tr.shape[2]):
        ax[0, j].plot(t, deg(tr[:, 0, i]), lw=.8); ax[1, j].plot(t, deg(tr[:, 3, i]), lw=.5); ax[2, j].plot(t, 100 * tr[:, 4, i], lw=.6)
    ax[0, j].axhline(180, color="k", ls=":"); ax[0, j].set_title(f"{nom} — montée, 8 tirages randomisés")
    ax[0, j].set_ylabel("α (°)"); ax[1, j].set_ylabel("φ_cmd (°)"); ax[2, j].set_ylabel("gaz (%)"); ax[2, j].set_xlabel("t (s)")
    for k in range(3): ax[k, j].grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "montee.png"), dpi=80); plt.close()

# tenue : écart au sommet sur les 8 dernières secondes de la montée
fig, ax = plt.subplots(2, 2, figsize=(14, 6), sharex=True)
for j, nom in enumerate(ctrls):
    tr = T[(nom, "montee")][-800:]; t = t_ax(tr) + 12
    for i in range(tr.shape[2]):
        ax[0, j].plot(t, deg(E.np.angle(np.exp(1j * (tr[:, 0, i] - np.pi)))), lw=.8); ax[1, j].plot(t, deg(tr[:, 3, i]), lw=.6)
    ax[0, j].set_ylim(-6, 6); ax[0, j].set_title(f"{nom} — tenue (δ = α − π)"); ax[0, j].set_ylabel("δ (°)")
    ax[1, j].set_ylabel("φ_cmd (°)"); ax[1, j].set_xlabel("t (s)")
    for k in range(2): ax[k, j].grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "tenue.png"), dpi=80); plt.close()

# rattrapage : taux en fonction de l'amplitude, pour 3 durées ; exemple à 2 N·m × 100 ms
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
for k, d in enumerate((50, 100, 200)):
    for nom in ctrls:
        r = R[nom][f"poussee_{d}ms"]; x = np.array(r["amps"]) * d / 1000
        ax[k].plot(x, 100 * np.array(r["rattrape"]), "-o", ms=3, color=coul[nom], label=f"{nom} : rattrapé (repompage permis)")
        ax[k].plot(x, 100 * np.array(r["sans_sortie"]), "--", color=coul[nom], label=f"{nom} : sans sortie de ±30°")
    ax[k].set_title(f"poussée de {d} ms au sommet"); ax[k].set_xlabel("impulsion (N·m·s)"); ax[k].set_ylabel("%"); ax[k].grid(alpha=.3)
ax[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "rattrapage.png"), dpi=80); plt.close()
fig, ax = plt.subplots(3, 2, figsize=(14, 7), sharex=True)
for j, nom in enumerate(ctrls):
    tr = T[(nom, "poussee_ex")]; t = t_ax(tr)
    for i in range(tr.shape[2]):
        ax[0, j].plot(t, deg(tr[:, 0, i]), lw=.8); ax[1, j].plot(t, deg(tr[:, 3, i]), lw=.5); ax[2, j].plot(t, 100 * tr[:, 4, i], lw=.6)
    ax[0, j].axvline(3.0, color="k", ls=":"); ax[0, j].set_title(f"{nom} — poussée 2 N·m × 100 ms à t = 3 s (8 tirages)")
    ax[0, j].set_ylabel("α (°)"); ax[1, j].set_ylabel("φ_cmd (°)"); ax[2, j].set_ylabel("gaz (%)"); ax[2, j].set_xlabel("t (s)")
    for k in range(3): ax[k, j].grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "rattrapage_exemple.png"), dpi=80); plt.close()

# fonctionnement continu, poussées aléatoires jusqu'à 2 N·m
fig, ax = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
for j, nom in enumerate(ctrls):
    tr = T[(nom, "continu")]; t = t_ax(tr)
    for i in range(3):
        ax[j].plot(t, deg(tr[:, 0, i]), lw=.7)
    ax[j].set_title(f"{nom} — 60 s, poussées aléatoires (0-2 N·m, 20-200 ms, ~toutes les 4 s) ; "
                    f"temps tenu à 5° : {100*R[nom]['continu_2Nm']['tenu_moy']:.0f} %"); ax[j].set_ylabel("α (°)"); ax[j].grid(alpha=.3)
ax[1].set_xlabel("t (s)")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "continu.png"), dpi=80); plt.close()

# consigne
if a.consigne:
    tr = T[("PPO consigne", "consigne")]; t = t_ax(tr)
    fig, ax = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    for i in range(3):
        ax[0].plot(t, deg(E.np.angle(np.exp(1j * (tr[:, 0, i] - np.pi)))), lw=.8, color=f"C{i}")
        ax[0].plot(t, deg(tr[:, 5, i]), ":", color=f"C{i}")
        ax[1].plot(t, deg(tr[:, 3, i]), lw=.6); ax[2].plot(t, 100 * tr[:, 4, i], lw=.6)
    ax[0].set_ylim(-45, 45); ax[0].set_ylabel("δ et δ_ref (°)"); ax[1].set_ylabel("φ_cmd (°)"); ax[2].set_ylabel("gaz (%)")
    ax[0].set_title("PPO avec consigne d'angle δ_ref (pointillés)"); ax[2].set_xlabel("t (s)")
    for k in range(3): ax[k].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "consigne.png"), dpi=80); plt.close()

# apprentissage
runs = list(a.courbes) + [os.path.dirname(a.politique)] + ([os.path.dirname(a.consigne)] if a.consigne else [])
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
for rd in runs:
    j = json.load(open(os.path.join(rd, "journal.json")))
    c = j["courbe"]; x = np.array([e["pas"] for e in c]) / 1e9; nm = os.path.basename(rd)
    ax[0].plot(x, [e["r"] for e in c], label=nm); ax[1].plot(x, [e["haut"] for e in c], label=nm)
    ev = j["evals"]; xe = np.array([e["pas"] for e in ev]) / 1e9
    ax[2].plot(xe, [100 * e["montee"]["reussite"] for e in ev], "-o", ms=3, label=f"{nm} : réussite montée")
    ax[2].plot(xe, [100 * np.mean(e["poussee"]["rattrape"]) for e in ev], "--", label=f"{nm} : rattrapage (moy. 0-4 N·m)")
ax[2].axhline(100 * R["ligne de base"]["montee"]["reussite"], color="k", ls=":", label="ligne de base : montée")
ax[0].set_title("récompense moyenne par pas"); ax[1].set_title("fraction du temps à |δ| < 5° (entraînement)")
ax[2].set_title("évaluations (env. randomisés)")
for k in range(3): ax[k].set_xlabel("G pas simulés"); ax[k].grid(alpha=.3); ax[k].legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "apprentissage.png"), dpi=80); plt.close()
print("figures écrites")
