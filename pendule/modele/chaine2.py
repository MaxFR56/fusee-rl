"""[sim_fidele] copie de tete_seule2/chaine2.py sur env_fidele : ε de la plante gardé (eps=None), CS=0 dans le modèle du
contrôleur, durées des phases « coupé » suivies (n_seg, max_run, t_coupe) pour comparer des distributions.
Chaîne complète v2 (procédure proposée pour le banc), simulée sur env_jax randomisé :
  1. montée + tenue : rl_banc2/politique_final_sure.npz (gaz ≤ 0,65) pendant T_montee ;
  2. TENUE AU GAZ CONSTANT g_f, tête pilotée par LQR (coordonnées z, gains pour la poussée te(g_f)), tête visée au centre :
     l'observateur estime la perturbation d (couple parasite − ω0²·biais codeur) avec un gain rapide (qd_gaz) ;
  3. COUPURE OPPORTUNISTE : après T_min, dès que |ż̂| < v_seuil et |couple net estimé| < n_seuil (sinon au plus tard T_max) ;
  4. GAZ 0 : loi tête seule ("garage" actif par défaut, "lqr", "aucune" ou politique RL), observateur au gain lent (qd_seul) ;
     mode hybride optionnel : si |δ̂ − δ̂_eq| > seuil_imp → impulsion de gaz (retour à l'étape 2 pendant t_imp, comptée).
Sorties par tirage : temps tenu après coupure (|δ| < 10°), instant de coupure, état à la coupure, impulsions."""
import functools, numpy as np, jax, jax.numpy as jnp
import tete as T, pipeline as P
from evalue import cmds_sous_pas
E = T.E
SEUIL = np.radians(10.0)
RES = float(np.radians(1.0))


def loi_garage(xe, ph, uprev, pn, g):
    Kn, Kv, dum = g[0], g[1], g[2]
    r2 = pn["eta"] * E.G / (E.A * pn["w02"])
    dl = xe[:, 0] - pn["kap"] * ph - pn["eta"] * jnp.sin(ph)
    net = dl + r2 * jnp.sin(ph) + xe[:, 2] / pn["w02"]
    cible = jnp.arcsin(jnp.clip(jnp.sin(ph) - (Kn * net + Kv * xe[:, 1]) / r2, -0.985, 0.985))
    return uprev + jnp.clip(cible - uprev, -dum, dum), net


@functools.partial(jax.jit, static_argnames=("cfg", "nk", "k1", "kmin", "kmax", "loi", "hyb", "trace"))
def _run(key, cfg, nk, k1, kmin, kmax, g_f, Wsure, Wrl, Kgaz, Kts, L_gaz, L_seul, pn, mult, gg, seuils, hyb_par, loi, hyb, trace, eps_plant):
    n = mult["CJ"].shape[0]
    s = E.reset(key, n, cfg)
    s = E.appliquer_mult(s, mult, jax.random.fold_in(key, 77))          # [sim_fidele] « k » ×, « +k » +, « =k » =
    p = dict(s.p)
    p["eps"] = jnp.where(eps_plant > 0, jnp.broadcast_to(eps_plant, (n,)), p["eps"])
    s = s._replace(p=p)
    pnb = {kk: jnp.broadcast_to(v, (n,)) for kk, v in pn.items()}
    nds = jnp.round(pn["s_td"] / E.H).astype(jnp.int32) + 1
    ndg = jnp.round(pn["t_d"] / E.H).astype(jnp.int32) + 1
    z = jnp.zeros(n); v_s, n_s = seuils[0], seuils[1]
    seuil_imp, k_imp = hyb_par[0], hyb_par[1]
    def pas(c, k):
        (s, integ, xz, ph, wh, gzh, tth, hist, hg, coupe, k_cut, tchute, t_av, n_imp, imp_rest, cut_info, n_gaz, yd_prec, run, max_run, n_seg, runs) = c
        yd = E.wrap(s.am - jnp.pi); yp = s.pm
        # politique du banc
        integ = jnp.where(jnp.abs(yd) < E.ZONE_INTEG, jnp.clip(integ + yd * E.TS, -E.INTEG_MAX, E.INTEG_MAX), 0.0)
        o = jnp.stack([jnp.cos(s.am), jnp.sin(s.am), s.va_obs / 5.0, s.pm / E.PHI_MAX, s.u_prec[:, 0] / E.PHI_MAX,
                       s.u_prec[:, 1] / E.GAZ_MAX, z, integ / 0.05], -1)
        a0 = jnp.clip(P.mlp(Wsure, o), -1, 1)
        u_pol = a0[:, 0] * E.PHI_MAX; g_pol = jnp.minimum((a0[:, 1] + 1) * 0.5 * E.GAZ_MAX, 0.65)
        # observateur (démarre à k1)
        debut = k == k1
        xz = jnp.where(debut, jnp.stack([yd + pn["kap"] * yp + pn["eta"] * jnp.sin(yp), z, z], -1), xz)
        ph = jnp.where(debut, yp, ph); wh = jnp.where(debut, 0.0, wh)
        gzh = jnp.where(debut, s.u_prec[:, 1], gzh)
        tth = jnp.where(debut, E.t_ss(pnb, s.u_prec[:, 1], pnb["V0"] - pnb["kV"] * s.u_prec[:, 1] ** 2), tth)
        hist = jnp.where(debut, jnp.tile(s.u_prec[:, :1], (1, 3)), hist)
        hg = jnp.where(debut, jnp.tile(s.u_prec[:, 1:], (1, 4)), hg)
        ph = ph + 0.5 * (yp - ph)
        zm = yd + pn["kap"] * yp + pn["eta"] * jnp.sin(yp)
        gaz_on = ~coupe | (imp_rest > 0)
        L = jnp.where(gaz_on[:, None], L_gaz[None, :], L_seul[None, :])
        xe = xz + E.wrap(zm - xz[:, 0])[:, None] * L
        # loi au gaz (LQR, tête au centre)
        zr = xe[:, 0] + xe[:, 2] / pn["w02"]
        X = jnp.stack([zr, xe[:, 1], ph, z, hist[:, 0], hist[:, 1], hist[:, 2]], -1)
        u_gaz = jnp.clip(-(X * Kgaz[None, :]).sum(-1), -E.PHI_MAX, E.PHI_MAX)
        # loi tête seule
        u_gar, net = loi_garage(xe, ph, hist[:, 0], pn, gg)
        if loi == "garage":
            u_ts = u_gar
        elif loi == "aucune":
            u_ts = hist[:, 0]
        elif loi == "gel":       # [sim_fidele] garage puis GEL de la tête après gg[3] pas : le collage statique tient le bras
            u_ts = jnp.where(k - k_cut < gg[3], u_gar, hist[:, 0])
        elif loi == "lqr":
            u_ts = jnp.clip(-(X * Kts[None, :]).sum(-1), -E.PHI_MAX, E.PHI_MAX)
        elif loi == "lqr2":      # [tete_seule2] LQR borné à ±gg[0] et limité à gg[2] rad/pas (gg[1] : zone morte sur zr, rad)
            zr_m = jnp.sign(zr) * jnp.maximum(jnp.abs(zr) - gg[1], 0.0)
            X2 = jnp.stack([zr_m, xe[:, 1], ph, z, hist[:, 0], hist[:, 1], hist[:, 2]], -1)
            u_l = jnp.clip(-(X2 * Kts[None, :]).sum(-1), -gg[0], gg[0])
            u_ts = hist[:, 0] + jnp.clip(u_l - hist[:, 0], -gg[2], gg[2])
        elif loi == "res":
            zr_ = xe[:, 0] + xe[:, 2] / pn["w02"]
            tsc = jnp.clip((k - k_cut) * E.TS / 30.0, 0.0, 1.0)
            feat = jnp.clip(jnp.stack([zr_ / 0.01, xe[:, 1] / 0.05, xe[:, 2] / 0.5, ph / E.PHI_MAX, wh / 5.0, hist[:, 0] / E.PHI_MAX,
                                       hist[:, 1] / E.PHI_MAX, net / 0.01, (yd - yd_prec) / E.QA, tsc], -1), -10, 10)
            u_ts = jnp.clip(u_gar + RES * jnp.clip(P.mlp(Wrl, feat)[:, 0], -1, 1), -E.PHI_MAX, E.PHI_MAX)
        else:
            feat = jnp.stack([zr / 0.01, xe[:, 1] / 0.05, xe[:, 2] / 0.5, ph / E.PHI_MAX, wh / 5.0, hist[:, 0] / E.PHI_MAX,
                              hist[:, 1] / E.PHI_MAX, net / 0.01], -1)
            u_ts = jnp.clip(P.mlp(Wrl, feat)[:, 0], -1, 1) * E.PHI_MAX
        # décision de coupure
        calme = (jnp.abs(xe[:, 1]) < v_s) & (jnp.abs(net) < n_s)
        nouvelle = (~coupe) & (k >= kmin) & (calme | (k >= kmax))
        k_cut = jnp.where(nouvelle, k, k_cut)
        coupe = coupe | nouvelle
        # hybride : impulsion de gaz (retour à la loi au gaz) si l'écart estimé à l'équilibre dépasse le seuil
        if hyb:
            # imp_rest > 0 : nombre de pas depuis le début de l'impulsion ; fin si (≥ t_imp et calme) ou ≥ 3 s
            dep = coupe & (imp_rest <= 0) & (jnp.abs(net) > seuil_imp) & (tchute < 0)
            n_imp = n_imp + dep
            fin_imp = (imp_rest > 0) & (((imp_rest >= k_imp) & calme) | (imp_rest >= 300))
            imp_rest = jnp.where(dep, 1, jnp.where(fin_imp, 0, jnp.where(imp_rest > 0, imp_rest + 1, 0)))
        en_gaz = ~coupe | (imp_rest > 0)
        ph0 = k < k1
        u = jnp.where(ph0, u_pol, jnp.where(en_gaz, u_gaz, u_ts))
        g = jnp.where(ph0, g_pol, jnp.where(en_gaz, g_f, 0.0))
        s, cmd = E.avancer(s, jnp.stack([u, g], -1), cfg)
        css = cmds_sous_pas(hist, nds)
        cgs = P.gaz_sub(hg, ndg)
        xz, ph, wh, gzh, tth = T.predire_gaz_jax(xe, ph, wh, css, gzh, tth, cgs, pnb)
        hist = jnp.concatenate([u[:, None], hist[:, :2]], 1)
        hg = jnp.concatenate([g[:, None], hg[:, :3]], 1)
        dd = jnp.abs(E.wrap(s.x[0] - jnp.pi))
        tombe = (dd > SEUIL) & (k >= k1)
        t_av = jnp.where(tombe & ~coupe & (t_av < 0), k * E.TS, t_av)
        tchute = jnp.where(tombe & coupe & (tchute < 0) & (t_av < 0), (k - k_cut) * E.TS, tchute)
        r2v = s.p["eta"] * E.G / (E.A * s.p["w02"])
        net_vrai = E.wrap(s.x[0] - jnp.pi) + s.p["c_par"] / s.p["w02"] + r2v * jnp.sin(s.x[2])
        info = jnp.stack([xe[:, 2] - (s.p["c_par"] - s.p["w02"] * s.p["biais_a"]), net_vrai, s.x[1], s.x[2]], 0)
        cut_info = jnp.where(nouvelle[None, :], info, cut_info)
        tr = (E.wrap(s.x[0] - jnp.pi)[:6], u[:6], g[:6], net_vrai[:6], net[:6]) if trace else None
        n_gaz = n_gaz + (coupe & en_gaz & (tchute < 0))
        vivant = coupe & (tchute < 0) & (t_av < 0)
        en_coupe = vivant & ~en_gaz
        fin_run = (run > 0) & ~en_coupe
        idx = jnp.clip(n_seg - 1, 0, runs.shape[1] - 1)
        runs = jnp.where(fin_run[:, None] & (jnp.arange(runs.shape[1])[None, :] == idx[:, None]), run[:, None], runs)
        n_seg = n_seg + (en_coupe & (run == 0))
        run = jnp.where(en_coupe, run + 1, 0)
        max_run = jnp.maximum(max_run, run)
        return (s, integ, xz, ph, wh, gzh, tth, hist, hg, coupe, k_cut, tchute, t_av, n_imp, imp_rest, cut_info, n_gaz, yd, run, max_run, n_seg, runs), tr
    zb = jnp.zeros(n, bool)
    c0 = (s, z, jnp.zeros((n, 3)), z, z, z, z, jnp.zeros((n, 3)), jnp.zeros((n, 4)), zb, jnp.full((n,), nk, jnp.int32),
          jnp.full((n,), -1.0), jnp.full((n,), -1.0), z, jnp.zeros(n, jnp.int32), jnp.zeros((4, n)), z, z, jnp.zeros(n, jnp.int32), jnp.zeros(n, jnp.int32), jnp.zeros(n, jnp.int32), jnp.zeros((n, 64), jnp.int32))
    c, tr = jax.lax.scan(pas, c0, jnp.arange(nk))
    s = c[0]
    out = dict(tchute=c[11], t_av=c[12], k_cut=c[10], n_imp=c[13], err_d=c[15][0], net_cut=c[15][1], v_cut=c[15][2],
               phi_cut=c[15][3], n_gaz=c[16], run_fin=c[18], max_run=c[19], n_seg=c[20], runs=c[21], CJ=s.p["CJ"], c_par=s.p["c_par"], biais=s.p["biais_a"], kap=s.p["kap"], w02=s.p["w02"],
               sT=s.p["sT"])
    return out, tr


def chaine(n=2048, graine=0, T_montee=6.0, T_min=4.0, T_max=8.0, T_seul=30.0, g_f=0.30, loi="garage", Wrl=None,
           lqr_kw=None, qd_gaz=0.2, qd_seul=0.05, garage_g=(1.0, 0.0, np.radians(0.5)), seuils=(np.radians(0.3), np.radians(0.2)),
           hyb=False, seuil_imp=np.radians(0.8), t_imp=1.0, rando=1.0, bruit=1.0, mult=None, poussee=0.0, trace=False, p_ctrl=None,
           eps=None):
    cfg = E.Config(rando=rando, bruit=bruit, poussee_max=poussee, poussee_periode=5.0, gaz_plafond=0.65, init="bas")
    k1 = int(T_montee / E.TS); kmin = k1 + int(T_min / E.TS); kmax = k1 + int(T_max / E.TS)
    nk = kmax + int(T_seul / E.TS)
    lqr_kw = lqr_kw or dict(q=(1.0, 0.05, 0, 0), r=1e-2, rdu=1.0)
    pn_np = T.params_nom()
    if p_ctrl: pn_np.update(p_ctrl)
    pnb_np = {k: np.float32(v) for k, v in pn_np.items()}
    V_ = pn_np["V0"] - pn_np["kV"] * g_f ** 2
    x = max(g_f * V_ - pn_np["tx0"], 0); te = pn_np["sT"] * (pn_np["tk"] * x * x + pn_np["tc"] * x)
    te_lqr = 0.0 if loi in ("lqr", "lqr2") else te
    Kgaz = T.concevoir_z(pn_np, te=te, **lqr_kw)["Kc"]
    Kts = T.concevoir_z(pn_np, te=0.0, **lqr_kw)["Kc"]
    L_gaz = T.concevoir_z(pn_np, qa=1.0, qd=qd_gaz, **lqr_kw)["L"]
    L_seul = T.concevoir_z(pn_np, qa=1.0, qd=qd_seul, **lqr_kw)["L"]
    pn = {k: jnp.float32(v) for k, v in pn_np.items()}
    Wsure = P.charger_mlp(P.POL_SURE)
    if Wrl is None: Wrl = Wsure
    mult = mult or {}
    mm = {k: jnp.broadcast_to(jnp.asarray(mult.get(k, 0.0 if k.startswith("+") else 1.0), jnp.float32), (n,)) for k in set(mult) | {"CJ"}}
    f = lambda a: jnp.asarray(a, jnp.float32)
    out, tr = _run(jax.random.PRNGKey(graine), cfg, nk, k1, kmin, kmax, f(g_f), Wsure, Wrl, f(Kgaz), f(Kts), f(L_gaz), f(L_seul), pn, mm,
                   tuple(f(x) for x in garage_g), tuple(f(x) for x in seuils), (f(seuil_imp), jnp.int32(round(t_imp / E.TS))),
                   loi, hyb, trace, jnp.float32(-1.0 if eps is None else eps))
    out = {k: np.asarray(v) for k, v in out.items()}
    ok = out["t_av"] < 0
    tc = out["tchute"]
    t_fin = (nk - out["k_cut"]) * E.TS          # temps disponible après coupure
    t = np.minimum(np.where(ok, np.where(tc < 0, t_fin, tc), 0.0), T_seul)
    res = dict(avant_ok=float(ok.mean()), tient_30s=float((ok & (tc < 0) & (t_fin >= T_seul - 1e-6)).mean()) if not hyb else float((ok & (tc < 0)).mean()),
               t_med=float(np.median(t)), t_moy=float(t.mean()), t_p10=float(np.percentile(t, 10)), t_p25=float(np.percentile(t, 25)),
               t_cut_moy=float(((out["k_cut"] - k1) * E.TS)[ok].mean()), err_d_rms=float(np.sqrt(np.mean(out["err_d"][ok] ** 2))),
               net_cut_rms_deg=float(np.degrees(np.sqrt(np.mean(out["net_cut"][ok] ** 2)))),
               v_cut_rms_deg=float(np.degrees(np.sqrt(np.mean(out["v_cut"][ok] ** 2)))),
               imp_par_min=float(out["n_imp"].sum() / max(t.sum(), 1e-6) * 60),
               frac_gaz_apres=float(out["n_gaz"].sum() * E.TS / max(t.sum(), 1e-6)))
    if trace:
        return res, out, t, [np.asarray(x) for x in tr]
    return res, out, t
