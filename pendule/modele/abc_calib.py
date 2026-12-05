"""Calibration des constantes du banc θ par ABC séquentielle à vraisemblance synthétique (GPU, RTX 5090).
Pour chaque θ (M par tour) : K épisodes par procédure (nuisances randomisées : d, OU, bruits, poussée, servo…) ;
log-vraisemblance des observations d'APPRENTISSAGE (resultats/obs_reelles.json) sous la distribution simulée de θ.
Procédures : LQR tête seule (garage2) pur et hybride, ancienne loi (garage) pur et hybride, tenue/montée de politique_final
(plafond 0,65) et de politique_banc_gaz50 (plafond 0,5)."""
import os, sys, json, time
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)
os.environ["PARAMS_FIDELES"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "params_calib.json")
import numpy as np
import jax, jax.numpy as jnp
import chaine_fidele as CF, politique_stats as PS, env_fidele as E

PRIOR = dict(eta=("u", 0.85, 1.20), kap=("u", 0.0, 0.004), CJ=("l", 0.5, 2.5), eps=("l", 0.4, 2.0), CS=("u", 0.0, 0.6),
             vk=("l", 0.0005, 0.01), tx0=("u", 0.0, 0.5), s_td=("u", -0.0015, 0.002), ou_l=("u", 0.0, 0.12),
             c_h=("u", 0.0, 0.15), dw=("u", 0.0, 0.04))
CLE = dict(eta="eta", kap="+kap", CJ="CJ", eps="eps", CS="+CS", vk="+vk", tx0="+tx0", s_td="+s_td", ou_l="ou_l_s", c_h="+c_h", dw="c_par")
B2 = PENDULE_RL + "/rl_banc2/"
OBS = json.load(open("resultats/obs_reelles.json"))

def tirer(rng, M, prior):
    th = {}
    for k, (t, lo, hi) in prior.items():
        th[k] = np.exp(rng.uniform(np.log(lo), np.log(hi), M)) if t == "l" else rng.uniform(lo, hi, M)
    return th

def mult_de(th, K):
    return {CLE[k]: np.repeat(v, K).astype(np.float32) for k, v in th.items()}

def kde_log(x_sim, x_obs, h=0.12, plancher=1e-3, lo=0.2, hi=40.0):
    """log-densité (en log t) des observations sous un KDE des simulations (mélange avec une loi plate « plancher »)."""
    ls = np.log(np.clip(x_sim, lo, hi)); lo_ = np.log(np.clip(np.asarray(x_obs), lo, hi))
    f = np.exp(-0.5 * ((lo_[:, None] - ls[None, :]) / h) ** 2).mean(1) / (h * np.sqrt(2 * np.pi)) if len(ls) else np.zeros(len(lo_))
    return np.log((1 - plancher) * f + plancher / np.log(hi / lo))

def kde_lin(x_sim, x_obs, h, plancher=1e-3, lo=0.0, hi=1.0):
    x_sim = np.asarray(x_sim); x_obs = np.atleast_1d(x_obs)
    f = np.exp(-0.5 * ((x_obs[:, None] - x_sim[None, :]) / h) ** 2).mean(1) / (h * np.sqrt(2 * np.pi)) if len(x_sim) else np.zeros(len(x_obs))
    return np.log((1 - plancher) * f + plancher / (hi - lo))

def lancer_chaine(proc, hyb, mult, n, graine):
    """Découpe en lots de 8192 (mémoire GPU) ; renvoie t (pur) ou dict d'arrays (hybride)."""
    outs = []
    for i0 in range(0, n, 8192):
        m = {k: v[i0:i0 + 8192] for k, v in mult.items()}
        r, o, t = CF.jouer(proc, hyb, n=len(next(iter(m.values()))), graine=graine + i0, mult=m)
        outs.append((o, t))
    o = {k: np.concatenate([x[0][k] for x in outs]) for k in outs[0][0]}
    t = np.concatenate([x[1] for x in outs])
    return o, t

def lancer_politique(pol, plafond, mult, n, graine):
    S = []
    for i0 in range(0, n, 8192):
        m = {k: v[i0:i0 + 8192] for k, v in mult.items()}
        s, _ = PS.simuler(E, B2 + pol + ".npz", n=len(next(iter(m.values()))), graine=graine + i0, plafond=plafond, mult=m)
        S += s
    return S

def stats_hyb(o, t, idx):
    runs = o["runs"][idx] * 0.01; ns = o["n_seg"][idx]
    ph = np.concatenate([runs[i, :max(ns[i] - 1, 0)] for i in range(len(idx))] + [o["max_run"][idx][o["max_run"][idx] * 0.01 >= 10] * 0.01])
    tt = t[idx].sum()
    return ph, 60 * o["n_imp"][idx].sum() / max(tt, 1e-6), o["n_gaz"][idx].sum() * 0.01 / max(tt, 1e-6), np.mean(o["max_run"][idx] * 0.01 >= 10)

def loglik_groupe(R, M, K, obs, detail=False):
    """R : sorties brutes des procédures ; renvoie (M,) log-vraisemblances par procédure."""
    L = {}
    t = R["garage2_pur"]; L["garage2_pur"] = np.array([kde_log(t[m * K:(m + 1) * K], obs["garage2_pur"]).sum() for m in range(M)])
    t = R["garage_pur"]; L["garage_pur"] = np.array([kde_log(t[m * K:(m + 1) * K], obs["garage_pur"]).sum() for m in range(M)])
    for nom in ("garage2_hyb", "garage_hyb"):
        o, t = R[nom]; ob = obs[nom]; ll = np.zeros(M)
        for m in range(M):
            ph, rate, gaz, plong = stats_hyb(o, t, np.arange(m * K, (m + 1) * K))
            courts = [x for x in ob["phases"] if x < 10]
            l = kde_log(ph[ph < 10], courts).sum() if len(courts) else 0.0
            n_ph = len(ob["phases"]); p_l = (np.sum(ph >= 10) + 0.5) / (len(ph) + 1)
            l += ob["n_long"] * np.log(p_l) + (n_ph - ob["n_long"]) * np.log(1 - p_l)
            l += -0.5 * ((rate - ob["relances_min"]) / (0.15 * ob["relances_min"] + 1)) ** 2
            l += -0.5 * ((gaz - ob["gaz"]) / 0.08) ** 2
            ll[m] = l
        L[nom] = ll
    for nom in ("politique_final", "gaz50"):
        if nom not in obs: continue
        S = R[nom]; ll = np.zeros(M)
        for m in range(M):
            g = [s for s in S[m * K:(m + 1) * K]]
            gz = np.array([s["gaz"] for s in g if "gaz" in s]); pk = np.array([s["phi_sd"] < 1.0 for s in g if "gaz" in s])
            tm = np.array([s["t_montee"] for s in g if np.isfinite(s.get("t_montee", np.nan))])
            l = 0.0
            for ob in obs[nom]:
                l += kde_lin(gz, ob["gaz"], 0.01, lo=0, hi=0.65).sum()
                p = (pk.sum() + 0.5) / (len(pk) + 1); l += np.log(p if ob["phi_sd"] < 1 else 1 - p)
                l += kde_lin(tm, ob["t_montee"], 0.3, lo=0, hi=20).sum()
            ll[m] = l
        L[nom] = ll
    return L

def simuler_tout(th, K, graine, procs=None):
    M = len(next(iter(th.values()))); mult = mult_de(th, K); n = M * K
    procs = procs or ["garage2_pur", "garage_pur", "garage2_hyb", "garage_hyb", "politique_final", "gaz50"]
    R = {}
    for p in procs:
        t0 = time.time()
        if p == "garage2_pur": R[p] = lancer_chaine("garage2", False, mult, n, graine)[1]
        elif p == "garage_pur": R[p] = lancer_chaine("garage", False, mult, n, graine + 1)[1]
        elif p == "garage2_hyb": R[p] = lancer_chaine("garage2", True, mult, n, graine + 2)
        elif p == "garage_hyb": R[p] = lancer_chaine("garage", True, mult, n, graine + 3)
        elif p == "politique_final": R[p] = lancer_politique("politique_final", 0.65, mult, n, graine + 4)
        elif p == "politique_final_sure": R[p] = lancer_politique("politique_final_sure", 0.65, mult, n, graine + 5)
        elif p == "gaz50": R[p] = lancer_politique("politique_banc_gaz50", 0.5, mult, n, graine + 6)
        print("   %s : %.0f s" % (p, time.time() - t0), flush=True)
    return R

def resserrer(th, w, prior, frac=0.15):
    """Nouvelle boîte = quantiles pondérés 2-98 % des θ les plus vraisemblables (élargie de 20 %), bornée par le prior initial."""
    idx = np.argsort(-w)[:max(int(frac * len(w)), 16)]
    nb = {}
    for k, (t, lo0, hi0) in prior.items():
        v = th[k][idx]
        if t == "l":
            a, b = np.log(np.percentile(v, 2)), np.log(np.percentile(v, 98)); e = 0.2 * (b - a) + 1e-3
            nb[k] = ("l", max(np.exp(a - e), PRIOR[k][1]), min(np.exp(b + e), PRIOR[k][2]))
        else:
            a, b = np.percentile(v, 2), np.percentile(v, 98); e = 0.2 * (b - a) + 1e-6
            nb[k] = ("u", max(a - e, PRIOR[k][1]), min(b + e, PRIOR[k][2]))
    return nb

if __name__ == "__main__":
    M, K, TOURS = int(os.environ.get("M", 1024)), int(os.environ.get("K", 24)), int(os.environ.get("TOURS", 3))
    rng = np.random.default_rng(0)
    prior = dict(PRIOR); hist = []
    tous_th, tous_L = [], []
    for tour in range(TOURS):
        th = tirer(rng, M, prior)
        print("tour %d : prior %s" % (tour, {k: (round(v[1], 5), round(v[2], 5)) for k, v in prior.items()}), flush=True)
        R = simuler_tout(th, K, 1000 * tour)
        L = loglik_groupe(R, M, K, OBS["app"])
        tot = sum(L.values())
        tous_th.append(th); tous_L.append({k: v for k, v in L.items()})
        i = int(np.argmax(tot))
        print("tour %d : meilleure log-vraisemblance %.1f (%s) ; θ* = %s" % (tour, tot[i], {k: round(float(v[i]), 1) for k, v in L.items()},
              {k: round(float(v[i]), 5) for k, v in th.items()}), flush=True)
        hist.append(dict(prior=prior, best=float(tot[i]), th_best={k: float(v[i]) for k, v in th.items()}))
        np.savez("resultats/abc_tour%d.npz" % tour, **{"th_" + k: v for k, v in th.items()}, **{"L_" + k: v for k, v in L.items()})
        prior = resserrer(th, tot, prior)
    json.dump(hist, open("resultats/abc_hist.json", "w"), indent=1)
