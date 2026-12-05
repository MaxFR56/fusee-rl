"""Recherche des paramètres de la loi économe qui minimisent l'énergie (réussite ≥ 95 %) — 15/11/2026.
Étape 1 : recherche aléatoire (NC candidats × M tirages). Étape 2 : CMA-ES (diagonale) autour des meilleurs.
Sortie : resultats/recherche.npz, resultats/cmaes.json, journal à l'écran."""
import json, os, sys, time
import jax, jax.numpy as jnp, numpy as np
import env_jax as E, energie as EN

os.makedirs("resultats", exist_ok=True)
cfg = E.Config(rando=1.0, bruit=1.0, init="bas", T_ep=40.0)
d = np.load("table_K.npz"); tabG, tabK = jnp.asarray(d["G"]), jnp.asarray(d["K"])
NOMS = ["G_p", "win", "phi_p", "E_ref", "G_idle", "G_h", "seuil", "vmax", "dE", "G_eco", "t_desc", "v_desc"]
T_TENUE = float(os.environ.get("T_TENUE", "10"))     # coût = énergie de montée + T_TENUE × puissance de tenue
BAS = np.array([0.10, np.radians(5), np.radians(20), 1.00, 0.00, 0.20, np.radians(5), 1.0, 0.0, 0.15, 0.3, 0.02], np.float32)
HAUT = np.array([0.80, np.pi, np.radians(80), 1.25, 0.20, 0.70, np.radians(25), 5.0, 0.15, 0.60, 3.0, 0.40], np.float32)

HORIZON = float(os.environ.get("HORIZON", "30"))
ev = jax.jit(lambda th, k, p: EN.evaluer(th, k, cfg, T=HORIZON, tabG=tabG, tabK=tabK, p=p))


CALIBRE = os.environ.get("CALIBRE") == "1"        # couple parasite et biais du codeur connus (mesurés) → compensés
SUFFIXE = os.environ.get("SUFFIXE", "")
MESURE = os.environ.get("MESURE") == "1"          # couple parasite et biais mesurés avec erreur → anticipés par la loi
ERR_C, ERR_B = 0.01, np.radians(0.1)               # erreurs de mesure : ±0,01 N·m, ±0,1°


def mesurer(p, key):
    k1, k2 = jax.random.split(key); n = p["c_par"].shape[0]
    p = dict(p)
    p["c_par_est"] = p["c_par"] + jax.random.uniform(k1, (n,), minval=-ERR_C, maxval=ERR_C) * p["w02"] / p["mgr"]
    # la loi fait d = α_mesuré − π + biais_est ; α_mesuré = α + biais_a → biais_est ≈ −biais_a
    p["biais_est"] = -p["biais_a"] + jax.random.uniform(k2, (n,), minval=-ERR_B, maxval=ERR_B)
    return p


REUSSITE_MIN = float(os.environ.get("REUSSITE_MIN", "0.95"))


def score(X, M, key):
    """X (C, n) dans [0,1] → coût, réussite, (énergie de montée, puissance de tenue) (sur M tirages chacun)."""
    C = X.shape[0]; V = BAS + X * (HAUT - BAS)
    Vr = np.repeat(V, M, axis=0)
    th = EN.Theta(*[jnp.asarray(Vr[:, i]) for i in range(len(NOMS))])
    p = E.tirer_params(jax.random.fold_in(key, 99), C * M, cfg)
    if CALIBRE:
        p = dict(p); p["c_par"] = jnp.zeros(C * M); p["biais_a"] = jnp.zeros(C * M)
    if MESURE:
        p = mesurer(p, jax.random.fold_in(key, 7))
    r = ev(th, key, p)
    ok = np.asarray(r["ok"]).reshape(C, M); En = np.asarray(r["E"]).reshape(C, M); Pt = np.asarray(r["P_tenue"]).reshape(C, M)
    Et = np.asarray(r["Etot"]).reshape(C, M)
    taux = ok.mean(1)
    Em = np.array([np.mean(e[o]) if o.any() else 1e4 for e, o in zip(En, ok)])
    Pm = np.array([np.mean(q[o]) if o.any() else 1e3 for q, o in zip(Pt, ok)])
    Etm = np.array([np.mean(q[o]) if o.any() else 1e5 for q, o in zip(Et, ok)])
    cout = Etm + 5000.0 * np.maximum(0.0, REUSSITE_MIN - taux)        # énergie totale sur l'horizon (monter + stabiliser + tenir)
    return cout, taux, np.stack([Em, Pm], -1)


def vers_dict(x):
    v = BAS + x * (HAUT - BAS)
    return {n: (float(np.degrees(v[i])) if n in ("win", "phi_p", "seuil") else float(v[i])) for i, n in enumerate(NOMS)}


if __name__ == "__main__":
    rng = np.random.default_rng(1115)
    NC, M, LOT = int(sys.argv[1]) if len(sys.argv) > 1 else 8192, 16, 256
    t0 = time.time(); Xs, Cs, Ts, Es = [], [], [], []
    for i in range(0, NC, LOT):
        X = rng.uniform(0, 1, (LOT, len(NOMS))).astype(np.float32)
        X[: LOT // 4, 4] = 0.0                           # un quart avec moteur coupé hors impulsions
        c, t, e = score(X, M, jax.random.PRNGKey(i))
        Xs.append(X); Cs.append(c); Ts.append(t); Es.append(e)
        if i % (LOT * 8) == 0:
            b = np.argmin(np.concatenate(Cs))
            print(f"{i + LOT:6d} candidats ({time.time() - t0:5.0f} s) : meilleur coût {np.concatenate(Cs)[b]:.0f} J, réussite {np.concatenate(Ts)[b]*100:.0f} %", flush=True)
    X, C, T, En = map(np.concatenate, (Xs, Cs, Ts, Es))
    np.savez(f"resultats/recherche_total{HORIZON:g}s{SUFFIXE}.npz", X=X, C=C, T=T, E=En)
    ordre = np.argsort(C)[:10]
    print("\n10 meilleurs (recherche aléatoire, 16 tirages) :")
    for j in ordre:
        print(f"  {C[j]:6.0f} J (montée {En[j][0]:5.0f} J, tenue {En[j][1]:4.1f} W)  réussite {T[j]*100:3.0f} %  {json.dumps({k: round(v, 3) for k, v in vers_dict(X[j]).items()})}")
    # CMA-ES diagonal (sep-CMA) autour du meilleur, réévalué sur 64 tirages
    m = X[ordre[0]].copy(); sig = 0.15; lam = 48; mu = 12; M2 = int(os.environ.get("M2", "64"))
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); w /= w.sum()
    Cdiag = np.ones(len(NOMS)); best = (1e9, None, None, None)
    for gen in range(60):
        Z = rng.standard_normal((lam, len(NOMS))); Y = np.clip(m + sig * Z * np.sqrt(Cdiag), 0, 1).astype(np.float32)
        c, t, e = score(Y, M2, jax.random.PRNGKey(100000 + gen))
        o = np.argsort(c)
        if c[o[0]] < best[0]: best = (float(c[o[0]]), Y[o[0]].copy(), float(t[o[0]]), e[o[0]].tolist())
        zsel = (Y[o[:mu]] - m) / (sig * np.sqrt(Cdiag) + 1e-9)
        m = np.clip((w[:, None] * Y[o[:mu]]).sum(0), 0, 1)
        Cdiag = 0.8 * Cdiag + 0.2 * (w[:, None] * zsel ** 2).sum(0) * Cdiag
        sig *= np.exp(0.2 * (np.mean(np.linalg.norm(zsel, axis=1)) / np.sqrt(len(NOMS)) - 1))
        sig = float(np.clip(sig, 0.01, 0.3))
        if gen % 5 == 0:
            print(f"CMA gén {gen:2d} : meilleur {best[0]:.0f} (montée {best[3][0]:.0f} J, tenue {best[3][1]:.1f} W, réussite {best[2]*100:.0f} %), σ {sig:.3f}", flush=True)
    res = dict(cout=best[0], E_total=best[0], horizon=HORIZON, reussite=best[2], E_montee=best[3][0], P_tenue=best[3][1], params=vers_dict(best[1]), x=best[1].tolist())
    json.dump(res, open(f"resultats/cmaes_total{HORIZON:g}s{SUFFIXE}.json", "w"), indent=1)
    print("\nRésultat CMA-ES :", json.dumps(res["params"], indent=1), f"\nmontée {best[3][0]:.0f} J, tenue {best[3][1]:.1f} W, réussite {best[2]*100:.0f} %")
