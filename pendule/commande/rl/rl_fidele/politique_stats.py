"""Statistiques des politiques RL : montée (temps jusqu'au 1er passage |δ| < 5° et tenue), tenue (gaz moyen, écart-type de la tête,
|δ| rms, puissance moteur selon energie_ref) — mêmes définitions au banc (journaux) et en simulation."""
import os, json, numpy as np
R_EFF, KT_M, KQ, Q0, KTH = 0.11, 5.0e-3, 1.62e-8, 0.010, 1.57e-6
TX0, TK, TC, ST, MGR = 0.8452804684638977, 0.015162653289735317, 0.05746181309223175, 0.9914402961730957, 2.809443473815918

def p_moteur(g, V=12.0):
    x = np.clip(g * V - TX0, 0, None); T = ST * (TK * x * x + TC * x) * MGR; om = np.sqrt(T / KTH)
    I = np.where(g > 1e-3, (Q0 + KQ * om * om) / KT_M, 0); return R_EFF * I * I + KT_M * om * I

FB = dict(k=0.0154483, x0=5.1e-05, c=0.0221892)          # poussée recalée sur F_banc (resultats/poussee_fbanc.json)

def p_moteur_fb(g, V=12.0):
    x = np.clip(g * V - FB["x0"], 0, None); T = ST * (FB["k"] * x * x + FB["c"] * x) * MGR; om = np.sqrt(T / KTH)
    I = np.where(g > 1e-3, (Q0 + KQ * om * om) / KT_M, 0); return R_EFF * I * I + KT_M * om * I

def stats_serie(t, dl, phi, gaz, t0):
    """t (s), δ (rad), φ (rad), gaz (fraction) à 100 Hz ; t0 = début de la montée."""
    haut = np.abs(dl) < np.radians(5)
    k = np.where(haut & (t >= t0))[0]
    if len(k) == 0: return dict(t_montee=np.nan)
    km = k[0]
    sel = (t >= t[km] + 3.0) & (np.abs(dl) < np.radians(10))
    if sel.sum() < 100: return dict(t_montee=float(t[km] - t0))
    return dict(t_montee=float(t[km] - t0), gaz=float(gaz[sel].mean()), gaz_sd=float(gaz[sel].std()), phi_sd=float(np.degrees(phi[sel].std())),
                phi_m=float(np.degrees(phi[sel].mean())), d_rms=float(np.degrees(np.sqrt(np.mean(dl[sel] ** 2)))),
                d_m=float(np.degrees(dl[sel].mean())), P_mot=float(p_moteur(gaz[sel]).mean()), P_mot_fb=float(p_moteur_fb(gaz[sel]).mean()),
                dphi_rms=float(np.degrees(np.sqrt(np.mean(np.diff(phi[sel]) ** 2)))))

def reel(nom):
    import journaux as J
    d = J.lire(nom); L = d["L"]; m = d["Lmode"]
    i0 = np.argmax(m == "pompe")
    t = L[:, 0]; dl = (L[:, 1] - np.pi + np.pi) % (2 * np.pi) - np.pi
    fin = np.where(m == "fin")[0]; k1 = fin[0] if len(fin) else len(t)
    return stats_serie(t[:k1], dl[:k1], L[:k1, 3], L[:k1, 7] / 1000.0, t[i0])

def simuler(env, chemin_pol, n=512, T=20.0, graine=0, plafond=0.65, rando=1.0, bruit=1.0, mult=None):
    import jax, jax.numpy as jnp
    E = env
    cfg = E.Config(rando=rando, bruit=bruit, gaz_plafond=plafond, init="bas")
    s = E.reset(jax.random.PRNGKey(graine), n, cfg)
    if mult:
        s = E.appliquer_mult(s, mult, jax.random.PRNGKey(graine + 991))
    z = np.load(chemin_pol); W = [(jnp.asarray(z[f"w{i}"]), jnp.asarray(z[f"b{i}"])) for i in range(int(z["n_couches"]))]
    def mlp(x):
        for w, b in W[:-1]: x = jnp.tanh(x @ w + b)
        return x @ W[-1][0] + W[-1][1]
    obs_dim = W[0][0].shape[0]
    @jax.jit
    def run(s):
        def pas(s, _):
            o = E.observer(s)[:, :obs_dim]
            if o.shape[1] < obs_dim: o = jnp.concatenate([o, jnp.zeros((o.shape[0], obs_dim - o.shape[1]))], 1)   # [rl_fidele] aperçu nul
            act = jnp.clip(mlp(o), -1, 1)
            s2, cmd = E.avancer(s, E.action_vers_commande(act), cfg)
            return s2, (E.wrap(s2.x[0] - jnp.pi), s2.pm, cmd[:, 1])
        return jax.lax.scan(pas, s, None, length=int(T / E.TS))
    s2, (dl, pm, g) = run(s)
    dl, pm, g = (np.asarray(x) for x in (dl, pm, g))
    t = np.arange(dl.shape[0]) * E.TS
    S = [stats_serie(t, dl[:, i], pm[:, i], g[:, i], 0.0) for i in range(n)]
    P = {k: np.asarray(v) for k, v in s2.p.items()}
    return S, P

def resumer(S):
    keys = ["t_montee", "gaz", "phi_sd", "d_rms", "P_mot", "dphi_rms"]
    out = {}
    for k in keys:
        v = np.array([s.get(k, np.nan) for s in S], float); v = v[np.isfinite(v)]
        out[k] = np.percentile(v, [10, 50, 90]).tolist() if len(v) else [np.nan] * 3
    out["tenue_ok"] = float(np.mean([("gaz" in s) for s in S]))
    return out

if __name__ == "__main__":
    import sys, importlib
    RE = {}
    for nom in ["pf", "pf2", "pf_sure", "pf_sure2", "pfr", "banc50b", "banc50_s2", "banc50_s3", "b50", "b50_s2", "b50_s3", "pfc", "pfce"]:
        RE[nom] = reel(nom)
        print("réel %-10s %s" % (nom, {k: round(v, 3) for k, v in RE[nom].items()}), flush=True)
    json.dump(RE, open("resultats/politiques_reel.json", "w"), indent=1)
