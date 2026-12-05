"""Loi a posteriori lissée : log-vraisemblance synthétique moyennée sur les k plus proches voisins (θ normalisé dans le prior
initial), poids d'importance par tour, rééchantillonnage de 256 θ → params_fideles.json (v1)."""
import json, numpy as np
import abc_calib as A
H = json.load(open("resultats/abc_hist.json"))
TH, LT, LQ = [], [], []
for t, h in enumerate(H):
    z = np.load("resultats/abc_tour%d.npz" % t)
    TH.append({k[3:]: z[k] for k in z.files if k.startswith("th_")})
    LT.append(sum(z[k] for k in z.files if k.startswith("L_")))
    logq = np.zeros(len(LT[-1]))
    for k, (typ, lo, hi) in h["prior"].items():
        typ0, lo0, hi0 = A.PRIOR[k]
        logq += (-np.log(np.log(hi / lo)) + np.log(np.log(hi0 / lo0))) if typ == "l" else (-np.log(hi - lo) + np.log(hi0 - lo0))
    LQ.append(logq)
ks = list(A.PRIOR)
th = {k: np.concatenate([t[k] for t in TH]) for k in ks}
L = np.concatenate(LT); lq = np.concatenate(LQ)
def norm(k, v):
    typ, lo, hi = A.PRIOR[k]
    return (np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo)) if typ == "l" else (v - lo) / (hi - lo)
X = np.stack([norm(k, th[k]) for k in ks], 1)
K = 40
import scipy.spatial as sp
tree = sp.cKDTree(X); dist, idx = tree.query(X, K)
Ls = L[idx].mean(1)
lw = Ls - lq; w = np.exp(lw - lw.max()); w /= w.sum()
ess = 1 / np.sum(w ** 2)
print("échantillons %d, k = %d voisins, taille effective %.0f" % (len(w), K, ess))
def wq(v, q):
    i = np.argsort(v); c = np.cumsum(w[i]); return float(np.interp(q, c, v[i]))
post = {k: [wq(th[k], x) for x in (0.05, 0.25, 0.5, 0.75, 0.95)] for k in ks}
for k in ks: print("%-5s post q05/25/50/75/95 = %s" % (k, " ".join("%.4g" % x for x in post[k])))
rng = np.random.default_rng(1)
sel = rng.choice(len(w), 256, p=w)
# léger brouillage (10 % de l'écart-type a posteriori, dans l'espace normalisé) pour éviter les doublons exacts
Xs = X[sel] + rng.normal(0, 1, (256, len(ks))) * 0.1 * np.sqrt(np.cov(X.T, aweights=w).diagonal())[None, :]
Xs = np.clip(Xs, 0, 1)
def denorm(k, u):
    typ, lo, hi = A.PRIOR[k]
    return np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))) if typ == "l" else lo + u * (hi - lo)
samp = {k: denorm(k, Xs[:, i]) for i, k in enumerate(ks)}
cal = json.load(open("params_calib.json"))
nom = cal["nominal"]
# valeurs absolues pour l'environnement
Q = dict(eta=(nom["eta"] * samp["eta"]).tolist(), kap=samp["kap"].tolist(), CJ=(nom["CJ"] * samp["CJ"]).tolist(),
         eps=(nom["eps"] * samp["eps"]).tolist(), CS=samp["CS"].tolist(), vk=samp["vk"].tolist(),
         tx0=(nom["tx0"] + samp["tx0"]).tolist(), s_td=(nom["s_td"] + samp["s_td"]).tolist(),
         ou_l_s=samp["ou_l"].tolist(), c_h=samp["c_h"].tolist(), dw=samp["dw"].tolist())
med = {k: float(np.median(v)) for k, v in Q.items()}
v1 = dict(version="v1 (15/11/2026) : identification (servo, bras) + calibration ABC des constantes du banc sur les distributions réelles",
          nominal=dict(nom, **{k: med[k] for k in Q if k != "dw"}), distributions=cal["distributions"], posterieur=Q,
          posterieur_quantiles={k: [float(np.percentile(v, x)) for x in (5, 25, 50, 75, 95)] for k, v in Q.items()},
          abc=dict(ess=float(ess), voisins=K, n=int(len(w)), quantiles_mult=post))
v1["distributions"]["c_par_Nm"] = [-med["dw"], med["dw"]]        # utilisé seulement sans « posterieur »
json.dump(v1, open("params_fideles.json", "w"), indent=1)
json.dump(dict(post=post, ess=float(ess), med_abs=med), open("resultats/abc_post2.json", "w"), indent=1)
print("médianes absolues :", {k: round(v, 5) for k, v in med.items()})
