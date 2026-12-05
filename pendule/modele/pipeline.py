"""Chaîne complète simulée (env_jax de rl_banc2, randomisé) : montée + tenue par politique_final_sure.npz (gaz ≤ 0,65),
puis FONDU (contrôleur tête + gaz fixe puis rampe, observateur en z, gains LQR selon la poussée), puis GAZ 0 (loi tête seule).

Phases (pas de 10 ms) : [0, k1) politique RL du banc ; [k1, k2) gaz g_f constant ; [k2, k3) rampe g_f → 0 ; ≥ k3 gaz 0.
L'observateur (tete.predire_gaz_jax, paramètres NOMINAUX) démarre à k1.
Loi tête seule : "lqr" (gain K(te=0)), "aucune" (tête figée), ou une fonction loi(obs_feat) (RL).
"""
import functools, numpy as np, jax, jax.numpy as jnp
import tete as T
import os
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)
E = T.E
SEUIL = np.radians(10.0)
POL_SURE = PENDULE_RL + "/rl_banc2/politique_final_sure.npz"


def charger_mlp(chemin):
    z = np.load(chemin); n = int(z["n_couches"])
    return [(jnp.asarray(z[f"w{i}"]), jnp.asarray(z[f"b{i}"])) for i in range(n)]


def mlp(W, x):
    for w, b in W[:-1]:
        x = jnp.tanh(x @ w + b)
    return x @ W[-1][0] + W[-1][1]


def interp_gains(te_g, Kg, Lg, te):
    """Interpolation des gains normalisés par le levier L(te) = K − r2 + a·te."""
    idx = jnp.clip(jnp.searchsorted(te_g, te) - 1, 0, len(te_g) - 2)
    x = jnp.clip((te - te_g[idx]) / (te_g[idx + 1] - te_g[idx]), 0.0, 1.0)
    KL = Kg * Lg[:, None]
    kl = KL[idx] * (1 - x)[:, None] + KL[idx + 1] * x[:, None]
    Lte = Lg[idx] * (1 - x) + Lg[idx + 1] * x
    return kl / Lte[:, None]


def features(xe, ph, wh, hist, yd, yd_prec, pn):
    """Observation de la loi tête seule (RL), toutes calculables sur le Pi."""
    w02, r2 = pn["w02"], T.r2_de({k: float(v) for k, v in pn.items()}) if False else pn["eta"] * E.G / (E.A * pn["w02"])
    zr = xe[:, 0] + xe[:, 2] / w02
    dl = xe[:, 0] - pn["kap"] * ph - pn["eta"] * jnp.sin(ph)
    net = dl + r2 * jnp.sin(ph) + xe[:, 2] / w02          # couple net / ω0² (rad) : 0 = équilibre avec la tête actuelle
    return jnp.stack([zr / 0.01, xe[:, 1] / 0.05, xe[:, 2] / 0.5, ph / E.PHI_MAX, wh / 5.0, hist[:, 0] / E.PHI_MAX,
                      hist[:, 1] / E.PHI_MAX, net / 0.01, (yd - yd_prec) / E.QA], -1)
NFEAT = 9


def gaz_sub(hg, ndg):
    j = jnp.arange(E.NSOUS)
    i = jnp.clip(-((j - ndg) // E.NSOUS), 0, 3)
    return hg[:, i].T


@functools.partial(jax.jit, static_argnames=("cfg", "nk", "k1", "k2", "k3", "loi", "kphi", "rl_gaz", "trace", "garage_g"))
def _chaine(key, cfg, nk, k1, k2, k3, g_f, Wsure, Wrl, te_g, Kg, Lg, Lobs, pn, loi, kphi, rl_gaz, p_mod_mult, trace=False, garage_g=(0.3, 0.0, 0.0175)):
    n = p_mod_mult["CJ"].shape[0]
    s = E.reset(key, n, cfg)
    p = dict(s.p)
    for kk, m in p_mod_mult.items():
        p[kk] = p[kk] * m
    s = s._replace(p=p)
    pnb = {kk: jnp.broadcast_to(v, (n,)) for kk, v in pn.items()}
    nds = jnp.round(pn["s_td"] / E.H).astype(jnp.int32) + 1
    ndg = jnp.round(pn["t_d"] / E.H).astype(jnp.int32) + 1
    z = jnp.zeros(n)
    integ = z
    def pas(c, k):
        s, integ, xz, ph, wh, gzh, tth, hist, hg, yd_prec, tchute, t_out_fondu, n_imp, sumu2, cut_info = c
        yd = E.wrap(s.am - jnp.pi); yp = s.pm
        # --- politique du banc (phase 0)
        e = E.wrap(s.am - jnp.pi)
        integ = jnp.where(jnp.abs(e) < E.ZONE_INTEG, jnp.clip(integ + e * E.TS, -E.INTEG_MAX, E.INTEG_MAX), 0.0)
        o = jnp.stack([jnp.cos(s.am), jnp.sin(s.am), s.va_obs / 5.0, s.pm / E.PHI_MAX, s.u_prec[:, 0] / E.PHI_MAX,
                       s.u_prec[:, 1] / E.GAZ_MAX, z, integ / 0.05], -1)
        a0 = jnp.clip(mlp(Wsure, o), -1, 1)
        u_pol = a0[:, 0] * E.PHI_MAX; g_pol = jnp.minimum((a0[:, 1] + 1) * 0.5 * E.GAZ_MAX, 0.65)
        # --- observateur (démarre à k1)
        debut = k == k1
        K0 = pn["kap"] + pn["eta"] * jnp.cos(yp)
        xz = jnp.where(debut[None, None] if False else debut, jnp.stack([yd + pn["kap"] * yp + pn["eta"] * jnp.sin(yp),
                                                                          s.va_obs, z], -1), xz)
        ph = jnp.where(debut, yp, ph); wh = jnp.where(debut, 0.0, wh)
        gzh = jnp.where(debut, s.u_prec[:, 1], gzh)
        tth = jnp.where(debut, E.t_ss(pnb, s.u_prec[:, 1], pnb["V0"] - pnb["kV"] * s.u_prec[:, 1] ** 2), tth)
        hist = jnp.where(debut, jnp.tile(s.u_prec[:, :1], (1, 3)), hist)
        hg = jnp.where(debut, jnp.tile(s.u_prec[:, 1:], (1, 4)), hg)
        ph = ph + kphi * (yp - ph)
        zm = yd + pn["kap"] * yp + pn["eta"] * jnp.sin(yp)
        xe = xz + E.wrap(zm - xz[:, 0])[:, None] * Lobs[None, :]
        # --- loi fondu / tête seule
        Kt = interp_gains(te_g, Kg, Lg, tth)
        zr = xe[:, 0] + xe[:, 2] / pn["w02"]
        X = jnp.stack([zr, xe[:, 1], ph, z, hist[:, 0], hist[:, 1], hist[:, 2]], -1)
        u_lqr = jnp.clip(-(Kt * X).sum(-1), -E.PHI_MAX, E.PHI_MAX)
        g_fondu = jnp.where(k < k2, g_f, g_f * jnp.clip(1.0 - (k - k2) / max(k3 - k2, 1), 0.0, 1.0))
        feat = features(xe, ph, wh, hist, yd, yd_prec, pn)
        g_rl = jnp.zeros(n)
        if loi == "lqr":
            u_ts = u_lqr
        elif loi == "garage":
            # garage actif : la tête annule le couple net estimé (levier statique r2 sin φ), amorti par ż ; vitesse bornée
            Kn, Kv, dum = garage_g[0], garage_g[1], garage_g[2]
            r2 = pn["eta"] * E.G / (E.A * pn["w02"])
            dl = xe[:, 0] - pn["kap"] * ph - pn["eta"] * jnp.sin(ph)
            net = dl + r2 * jnp.sin(ph) + xe[:, 2] / pn["w02"]
            cible = jnp.arcsin(jnp.clip(jnp.sin(ph) - (Kn * net + Kv * xe[:, 1]) / r2, -0.985, 0.985))
            u_ts = hist[:, 0] + jnp.clip(cible - hist[:, 0], -dum, dum)
        elif loi == "aucune":
            u_ts = hist[:, 0]
        else:
            ar = jnp.clip(mlp(Wrl, feat), -1, 1)
            u_ts = ar[:, 0] * E.PHI_MAX
            if rl_gaz:
                g_rl = jnp.where(ar[:, 1] > 0, 0.25, 0.0)
        ph0 = k < k1; ph1 = (k >= k1) & (k < k3)
        u = jnp.where(ph0, u_pol, jnp.where(ph1, u_lqr, u_ts))
        g = jnp.where(ph0, g_pol, jnp.where(ph1, g_fondu, g_rl))
        s, cmd = E.avancer(s, jnp.stack([u, g], -1), cfg)
        # prédiction de l'observateur
        cs = jnp.concatenate([hist[:, :1], hist[:, :2]], 1)        # [u_{k−1}, u_{k−2}, u_{k−3}] vus pendant ce pas
        cs = T.E.jnp.stack([hist[:, 0], hist[:, 1], hist[:, 2]], 1) if False else hist
        from evalue import cmds_sous_pas
        css = cmds_sous_pas(hist, nds)
        hg2 = jnp.concatenate([hg[:, :1], hg[:, :3]], 1)            # (gaz appliqué = commande précédente : hg[:,0])
        cgs = gaz_sub(hg, ndg)
        xz, ph, wh, gzh, tth = T.predire_gaz_jax(xe, ph, wh, css, gzh, tth, cgs, pnb)
        hist = jnp.concatenate([u[:, None], hist[:, :2]], 1)
        hg = jnp.concatenate([g[:, None], hg[:, :3]], 1)
        dd = jnp.abs(E.wrap(s.x[0] - jnp.pi))
        tombe = (dd > SEUIL) & (k >= k1)
        t_out_fondu = jnp.where(tombe & (k < k3) & (t_out_fondu < 0), k * E.TS, t_out_fondu)
        tchute = jnp.where(tombe & (k >= k3) & (tchute < 0) & (t_out_fondu < 0), (k - k3) * E.TS, tchute)
        vivant = (k >= k3) & (tchute < 0) & (t_out_fondu < 0)
        n_imp = n_imp + (vivant & (g > 0) & (hg[:, 1] <= 0))
        sumu2 = sumu2 + vivant * u * u
        a_cut = (k == k3)
        r2v = s.p["eta"] * E.G / (E.A * s.p["w02"])
        net_vrai = E.wrap(s.x[0] - jnp.pi) + s.p["c_par"] / s.p["w02"] + r2v * jnp.sin(s.x[2])
        cut_info = jnp.where(a_cut[None] if False else a_cut, jnp.stack([xe[:, 2], net_vrai, s.x[1], s.x[2]], -1).T, cut_info)
        return (s, integ, xz, ph, wh, gzh, tth, hist, hg, yd, tchute, t_out_fondu, n_imp, sumu2, cut_info), (E.wrap(s.x[0] - jnp.pi)[:8], u[:8], g[:8], xe[:8, 2], s.x[2][:8], s.x[4][:8], tth[:8]) if trace else None
    c0 = (s, integ, jnp.zeros((n, 3)), z, z, z, z, jnp.zeros((n, 3)), jnp.zeros((n, 4)), z, jnp.full((n,), -1.0),
          jnp.full((n,), -1.0), z, z, jnp.zeros((4, n)))
    c, tr = jax.lax.scan(pas, c0, jnp.arange(nk))
    s = c[0]
    if trace: return tr
    return dict(tchute=c[10], t_fondu=c[11], n_imp=c[12], sumu2=c[13], d_vrai=s.p["c_par"] - s.p["w02"] * s.p["biais_a"],
                d_est=c[14][0], net_cut=c[14][1], v_cut=c[14][2], phi_cut=c[14][3], CJ=s.p["CJ"], c_par=s.p["c_par"], biais=s.p["biais_a"])


def chaine(n=1024, graine=0, T_montee=6.0, T_tenue_gaz=2.0, T_rampe=3.0, T_seul=30.0, g_f=0.20, loi="lqr", Wrl=None,
           lqr_kw=None, obs_kw=None, rando=1.0, bruit=1.0, mult=None, kphi=0.5, rl_gaz=False, p_ctrl=None, trace=False, garage_g=(0.3, 0.0, 0.0175)):
    cfg = E.Config(rando=rando, bruit=bruit, poussee_max=0.0, gaz_plafond=0.65, init="bas")
    k1 = int(T_montee / E.TS); k2 = k1 + int(T_tenue_gaz / E.TS); k3 = k2 + int(T_rampe / E.TS); nk = k3 + int(T_seul / E.TS)
    lqr_kw = lqr_kw or dict(q=(1.0, 0.05, 0, 0), r=1e-2, rdu=1.0)
    obs_kw = obs_kw or dict(qa=1.0)
    pn_np = T.params_nom()
    if p_ctrl: pn_np.update(p_ctrl)
    te_g, Kg = T.table_gains(pn_np, **lqr_kw)
    Lg = (pn_np["kap"] + pn_np["eta"]) - T.r2_de(pn_np) + E.A * te_g
    Mo = T.concevoir_z(pn_np, **lqr_kw, **obs_kw)
    pn = {k: jnp.float32(v) for k, v in pn_np.items()}
    Wsure = charger_mlp(POL_SURE)
    if Wrl is None: Wrl = Wsure
    mult = mult or {}
    mm = {k: jnp.full((n,), mult.get(k, 1.0), jnp.float32) for k in set(mult) | {"CJ"}}
    out = _chaine(jax.random.PRNGKey(graine), cfg, nk, k1, k2, k3, jnp.float32(g_f), Wsure, Wrl, jnp.asarray(te_g, jnp.float32),
                  jnp.asarray(Kg, jnp.float32), jnp.asarray(Lg, jnp.float32), jnp.asarray(Mo["L"], jnp.float32), pn, loi, kphi,
                  rl_gaz, mm, trace, tuple(float(x) for x in garage_g))
    if trace: return [np.asarray(x) for x in out]
    out = {k: np.asarray(v) for k, v in out.items()}
    tc = out["tchute"]; tf = out["t_fondu"]
    ok_f = tf < 0
    t = np.where(ok_f, np.where(tc < 0, T_seul, tc), 0.0)
    res = dict(fondu_ok=float(ok_f.mean()), tient_tout=float(((tc < 0) & ok_f).mean()),
               t_med=float(np.median(t)), t_moy=float(t.mean()), t_p10=float(np.percentile(t, 10)),
               imp_moy=float(out["n_imp"].mean()), err_d_rms=float(np.sqrt(np.mean((out["d_est"] - out["d_vrai"])[ok_f] ** 2))),
               net_cut_rms_deg=float(np.degrees(np.sqrt(np.mean(out["net_cut"][ok_f] ** 2)))),
               v_cut_rms_deg=float(np.degrees(np.sqrt(np.mean(out["v_cut"][ok_f] ** 2)))),
               phi_cut_rms_deg=float(np.degrees(np.sqrt(np.mean(out["phi_cut"][ok_f] ** 2)))))
    return res, out, t
