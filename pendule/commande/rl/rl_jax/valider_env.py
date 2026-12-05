#!/usr/bin/env python3
"""Validation de l'environnement JAX env_jax.py (14/11/2026).

(a) Concordance avec le modèle numpy (sim/commande.simuler_boucle), sans bruit ni randomisation :
      1. pompage en boucle ouverte (tête ±60° alternée toutes les 0,65 s, gaz 40 %), 8 s depuis le repos ;
      2. LQR au sommet (K_lqr_G55 avec gains φ et φ̇ mis à zéro, G0 = 0,55) depuis α = π + 10°, 3 s.
    Exécuté en float32 (cas d'usage réel), puis en float64 dans un sous-processus (JAX_ENABLE_X64) pour séparer
    les écarts d'arrondi d'une éventuelle erreur de structure (retards, ordre d'intégration).
(b) Rejeu de commandes réelles (logs du banc) par fenêtres de 4 s depuis l'état mesuré, toutes les fenêtres en un
    seul lot (integrer accepte des tableaux (T, N)).

Usage : python valider_env.py            (tout)
        python valider_env.py --a-seul   (cas a seulement, imprime une ligne JSON ; utilisé pour la passe float64)
"""
import os
import sys
import json
import subprocess
import time
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")   # la carte est partagée : pas de préallocation

import numpy as np
from scipy.signal import savgol_filter
import jax
import jax.numpy as jnp

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
sys.path.insert(0, PENDULE_RL + "/sim")
import env_jax as E          # noqa: E402
import pendule               # noqa: E402
import commande              # noqa: E402

X64 = bool(jax.config.read("jax_enable_x64"))
FLOTTANT = jnp.float64 if X64 else jnp.float32
DOSSIER_FIG = os.path.join(ICI, "figures")
DOSSIER_RES = os.path.join(ICI, "resultats")
DONNEES = PENDULE_RL + "/banc/essais/donnees"
V_FIXE = 11.7                # tension de bus fixe de simuler_boucle


# =============================================================================================== paramètres
def params_depuis_numpy(pn):
    """Dict de paramètres env_jax construit à partir de pendule.Params (valeurs float64 non arrondies)."""
    return dict(w02=pn.w02, bJ=pn.bJ, CJ=pn.CJ, caJ=pn.caJ, eta=pn.eta, kap=pn.kap,
                tk=pn.tk, tx0=pn.tx0, tc=pn.tc, sT=pn.s_T, tau_m=pn.tau_m, kp=pn.kp, mgr=pn.mgr, kT=pn.kT,
                s_ws=pn.s_ws, s_g=pn.s_g, s_b=pn.s_b, s_A=pn.s_A, s_Ai=pn.s_Ai, s_F=pn.s_F, s_eps=pn.s_eps,
                V0=V_FIXE, kV=0.0, s_td=pn.s_td, t_d=pn.t_d,
                biais_a=0.0, c_par=0.0, bruit_acc=0.0, bruit_va=0.0, bruit_phi=0.0)


def comparer_parametres():
    """Écart relatif maximal entre params_nominaux() (env) et pendule.Params() (numpy)."""
    pe = E.params_nominaux()
    pr = params_depuis_numpy(pendule.Params())
    ecarts = {}
    for k, v in pr.items():
        if k in ("V0", "kV"):
            continue
        ref = float(v)
        ecarts[k] = abs(float(pe[k]) - ref) / max(abs(ref), 1e-12)
    pire = max(ecarts, key=ecarts.get)
    return pire, ecarts[pire]


# =============================================================================================== (a) concordance
CFG_A = E.Config(rando=0, bruit=0, rampes=False, un_pas=False, poussee_max=0, init="bas")


def loi_pompage(k):
    """Pompage en boucle ouverte au pas de décision k : tête ±60° alternée toutes les 0,65 s (65 pas), gaz 40 %."""
    signe = 1.0 if (k // 65) % 2 == 0 else -1.0
    return signe * np.radians(60.0), 0.40


def gains_lqr():
    """K du LQR au sommet (G0 = 0,55) avec les gains sur φ et φ̇ annulés (l'env ne garde pas φ̇ mesuré)."""
    K = np.array([[-5.817, -1.108, -0.016, -0.028, 0.057]])   # gain LQR K_lqr_G55 (z = δα, α̇, φ, φ̇, u_{k-1})
    K[0, 2] = 0.0
    K[0, 3] = 0.0
    return K


def numpy_boucle(cas, s_eps=None):
    """Référence numpy : retourne (sorties de simuler_boucle (n, 7), commandes φ calculées à chaque décision).
    s_eps : largeur du tanh du frottement sec du servo (None = nominal 0,0053 rad/s)."""
    p = pendule.Params()
    if s_eps is not None:
        p.s_eps = s_eps
    cmds = []
    if cas == "pompage":
        G0, T = 0.0, 8.0
        x_init = (0.0, 0.0, 0.0, 0.0, 0.0)

        def loi(t, m, u_prec):
            u, g = loi_pompage(int(round(t / commande.TS)))
            cmds.append(u)
            return u, g
    else:
        G0, T = 0.55, 3.0
        K = gains_lqr()
        x_init = (np.pi + np.radians(10.0), 0.0, 0.0, 0.0, p.t_ss(G0, V_FIXE))

        def loi(t, m, u_prec):
            d = (m[0] - np.pi + np.pi) % (2 * np.pi) - np.pi
            u = float(-(K @ np.array([d, m[1], m[2], m[3], u_prec]))[0])
            cmds.append(u)
            return u, G0
    out = commande.simuler_boucle(p, None, G0, x_init, T=T, V=V_FIXE, loi=loi)
    return out, np.array(cmds)


def jax_boucle(cas, s_eps=None):
    """Même expérience avec env_jax.avancer. Retourne (états en fin de décision (n_dec, 5), commandes φ, gaz à l'ESC)."""
    if X64:
        p0 = params_depuis_numpy(pendule.Params())
    else:
        p0 = dict(E.params_nominaux())
        p0["V0"], p0["kV"] = np.float32(V_FIXE), np.float32(0.0)
    if s_eps is not None:
        p0["s_eps"] = s_eps
    p = {k: jnp.full((1,), v, FLOTTANT) for k, v in p0.items()}
    s = E.reset(jax.random.PRNGKey(0), 1, CFG_A, p)
    un = lambda v: jnp.full((1,), v, FLOTTANT)
    if cas == "pompage":
        G0, n_dec = 0.0, 800
        a0, tt0 = 0.0, 0.0
    else:
        G0, n_dec = 0.55, 300
        a0 = np.pi + np.radians(10.0)
        tt0 = E.t_ss(p, un(G0), p["V0"])[0]
    x0 = (un(a0), un(0.0), un(0.0), un(0.0), jnp.full((1,), tt0, FLOTTANT))
    am0 = jnp.round(x0[0] / E.QA) * E.QA
    s = s._replace(x=x0, gz=un(G0), hphi=jnp.zeros((1, 4), FLOTTANT), hgaz=jnp.full((1, 4), G0, FLOTTANT),
                   u_prec=jnp.stack([un(0.0), un(G0)], -1), am=am0, va=un(0.0), pm=un(0.0))
    K = jnp.asarray(gains_lqr()[0], FLOTTANT)
    phis_pompage = jnp.asarray([loi_pompage(k)[0] for k in range(n_dec)], FLOTTANT)

    def corps(s, k):
        if cas == "pompage":
            cmd = jnp.stack([jnp.full((1,), phis_pompage[k]), un(0.40)], -1)
        else:
            d = E.wrap(s.am - jnp.pi)
            u = -(K[0] * d + K[1] * s.va + K[2] * s.pm + K[4] * s.u_prec[:, 0])   # K[3] (φ̇) = 0
            cmd = jnp.stack([u, un(G0)], -1)
        s2, cmd = E.avancer(s, cmd, CFG_A)
        return s2, (jnp.stack(s2.x)[:, 0], cmd[0, 0], s2.gz[0])

    _, (xs, cmds, gz) = jax.jit(lambda s: jax.lax.scan(corps, s, jnp.arange(n_dec)))(s)
    return np.asarray(xs, float), np.asarray(cmds, float), np.asarray(gz, float)


def concordance(s_eps=None):
    """Compare JAX et numpy pour les deux cas ; retourne résumé + séries pour la figure."""
    res, series = {}, {}
    for cas in ("pompage", "lqr"):
        out, cmd_np = numpy_boucle(cas, s_eps)
        xs, cmd_jx, _ = jax_boucle(cas, s_eps)
        n_dec = xs.shape[0]
        idx = np.arange(1, n_dec + 1) * E.NSOUS - 1          # sous-pas de fin de chaque décision
        ref = out[idx]                                        # colonnes : t, α, α̇, φ, φ̇, T̃, gaz
        ea = np.degrees(np.abs(xs[:, 0] - ref[:, 1]))
        ep = np.degrees(np.abs(xs[:, 2] - ref[:, 3]))
        # premier pas de décision où les trajectoires se séparent (|Δα| ou |Δφ̇| > 1e-6) : mesure la part « exacte »
        sep = (np.abs(xs[:, 0] - ref[:, 1]) > 1e-6) | (np.abs(xs[:, 3] - ref[:, 4]) > 1e-6)
        res[cas] = dict(ecart_max_alpha_deg=float(ea.max()), ecart_max_phi_deg=float(ep.max()),
                        premier_pas_separe=int(np.argmax(sep)) if sep.any() else None,
                        ecart_max_alpha_dot_deg_s=float(np.degrees(np.abs(xs[:, 1] - ref[:, 2]).max())),
                        ecart_max_Ttilde=float(np.abs(xs[:, 4] - ref[:, 5]).max()),
                        ecart_max_cmd_phi_deg=float(np.degrees(np.abs(cmd_jx - cmd_np[:n_dec]).max())),
                        alpha_final_deg=dict(jax=float(np.degrees(xs[-1, 0])), numpy=float(np.degrees(ref[-1, 1]))),
                        duree_s=float(n_dec * E.TS))
        series[cas] = dict(t=(idx + 1) * E.H, a_jx=np.degrees(xs[:, 0]), a_np=np.degrees(ref[:, 1]),
                           p_jx=np.degrees(xs[:, 2]), p_np=np.degrees(ref[:, 3]), ea=ea)
    return res, series


def figure_concordance(series, res64):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    titres = dict(pompage="Pompage boucle ouverte (±60°, 40 %)", lqr="LQR au sommet depuis π + 10° (G0 = 55 %)")
    fig, ax = plt.subplots(3, 2, figsize=(15, 9), sharex="col")
    for j, cas in enumerate(("pompage", "lqr")):
        s = series[cas]
        ax[0, j].plot(s["t"], s["a_np"], lw=2.2, color="0.6", label="numpy (simuler_boucle)")
        ax[0, j].plot(s["t"], s["a_jx"], "--", lw=1.0, color="C0", label="JAX (env_jax.avancer, float32)")
        ax[0, j].set_ylabel("α (°)"); ax[0, j].set_title(titres[cas]); ax[0, j].legend(loc="best", fontsize=8)
        ax[1, j].plot(s["t"], s["p_np"], lw=2.2, color="0.6", label="numpy")
        ax[1, j].plot(s["t"], s["p_jx"], "--", lw=1.0, color="C1", label="JAX")
        ax[1, j].set_ylabel("φ (°)"); ax[1, j].legend(loc="best", fontsize=8)
        ax[2, j].semilogy(s["t"], np.maximum(s["ea"], 1e-9), lw=0.9, color="C3", label="|Δα| float32")
        if res64 and cas in res64:
            ax[2, j].axhline(res64[cas]["ecart_max_alpha_deg"] + 1e-12, color="k", ls=":", lw=1,
                             label=f"max |Δα| float64 = {res64[cas]['ecart_max_alpha_deg']:.1e}°")
        ax[2, j].axhline(0.1, color="0.5", ls="--", lw=0.8, label="objectif 0,1°")
        ax[2, j].set_ylabel("|Δα| (°)"); ax[2, j].set_xlabel("t (s)"); ax[2, j].legend(loc="best", fontsize=8)
        for a in ax[:, j]:
            a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(DOSSIER_FIG, "validation_numpy.png"), dpi=80)
    plt.close(fig)


# =============================================================================================== (b) rejeu
DT = 0.002                     # grille de mesure (500 Hz, comme rejeu.py)
SUR = int(round(DT / E.H))     # 4 sous-pas par point de mesure
FEN = 4.0                      # durée d'une fenêtre (s)
PHI0_SERVO = 2113              # position servo de la tête dans l'axe
V_REF = 12.0                   # tension de référence : le bus mesuré passe par un gaz « effectif » gaz·V_bus/V_REF


def lire_log(chemin):
    """Lit un log du banc : #C (us, pas, gaz ‰, V_bus), #S (us, pos), commandes servo #A v<pos> (us, pos)."""
    C, S, A = [], [], []
    with open(chemin) as f:
        for ligne in f:
            morceaux = ligne.split()
            if len(morceaux) < 2:
                continue
            rec = morceaux[1]
            if rec.startswith("#C,"):
                m = rec.split(",")
                C.append((float(m[1]), float(m[2]), float(m[3]), float(m[4])))
            elif rec.startswith("#S,"):
                m = rec.split(",")
                S.append((float(m[1]), float(m[2])))
            elif rec.startswith("#A,"):
                m = rec.split(",", 2)
                if m[2][:1] == "v" and m[2][1:].isdigit():
                    A.append((float(m[1]), min(3180, max(925, int(m[2][1:])))))   # bornes du firmware (rejeu.py)
    return np.array(C), np.array(S), np.array(A)


def fenetres(d, pas):
    """Débuts (indices de la grille 2 ms) des fenêtres de 4 s espacées de `pas` points contenant du gaz."""
    nf = d["nf"]
    return [i for i in range(0, len(d["tg"]) - nf, pas) if d["actif"][i:i + nf].any()]


def preparer_essai(chemin, p):
    """Grilles mesurées (2 ms) et entrées retardées sur la grille fine (0,5 ms)."""
    C, S, A = lire_log(chemin)
    t0 = C[0, 0]
    tc, ts = (C[:, 0] - t0) / 1e6, (S[:, 0] - t0) / 1e6
    # zéro du codeur : un nombre entier de tours (le compteur au repos vaut −2399 / −2406 ≈ −2400 = un tour)
    pas_repos = float(np.median(C[tc < 0.5, 1]))
    n_tours = int(np.round(pas_repos / 2400))
    tg = np.arange(max(tc[0], ts[0]) + 0.1, min(tc[-1], ts[-1]) - 0.1, DT)
    al = np.interp(tg, tc, (C[:, 1] - 2400 * n_tours) * 2 * np.pi / 2400)
    gz = np.interp(tg, tc, C[:, 2] / 1000.0)
    Vb = savgol_filter(np.interp(tg, tc, C[:, 3]), 101, 1)
    ph = -(np.interp(tg, ts, S[:, 1]) - PHI0_SERVO) * 2 * np.pi / 4096
    va = savgol_filter(al, 31, 3, deriv=1, delta=DT)
    dph = savgol_filter(ph, 21, 3, deriv=1, delta=DT)
    # grille fine : sous-pas i couvre [tf[i], tf[i] + h] ; tf[SUR·k] = tg[k]
    tf = tg[0] + E.H * np.arange(SUR * len(tg))
    pc = np.full(len(tf), ph[0])                        # consigne servo (marches horodatées par l'ESP32)
    for ta, pos in A:
        pc[tf >= (ta - t0) / 1e6] = -(pos - PHI0_SERVO) * 2 * np.pi / 4096
    g_eff = np.interp(tf, tc, C[:, 2] / 1000.0) * np.interp(tf, tg, Vb) / V_REF
    nds = int(np.round(float(p["s_td"]) / E.H)) + 1     # convention de simuler_boucle / env_jax.nd_retard
    ndg = int(np.round(float(p["t_d"]) / E.H)) + 1
    retarde = lambda x, n: np.concatenate([np.full(n, x[0]), x[:-n]])
    c_f, g_f = retarde(pc, nds), retarde(g_eff, ndg)
    # fenêtres de 4 s contenant du gaz (même critère que rejeu.py)
    actif = savgol_filter((gz > 0).astype(float), 501, 1) > 0.05
    nf = int(round(FEN / DT))
    # contrôle du zéro du codeur sur un intervalle calme (1-3 s : gaz nul, tête immobile) : l'équilibre statique
    # attendu dépend de la tête décentrée, (1 − r2)·sin α + r2·sin(α + φ) = 0
    calme = (tg > 1.0) & (tg < 3.0)
    a_calme, p_calme = float(np.median(al[calme])), float(np.median(ph[calme]))
    r2 = float(p["eta"]) * E.G / (E.A * float(p["w02"]))
    a_eq = -np.arctan2(r2 * np.sin(p_calme), 1 - r2 + r2 * np.cos(p_calme))
    return dict(tg=tg, al=al, va=va, ph=ph, dph=dph, gz=gz, Vb=Vb, c_f=c_f, g_f=g_f, actif=actif, nf=nf,
                pas_repos=pas_repos, n_tours=n_tours, a_repos_deg=float(np.degrees(a_calme)),
                a_eq_attendu_deg=float(np.degrees(a_eq)), nds=nds, ndg=ndg)


def rejouer_essai(d, p0, fen):
    """Simule les fenêtres `fen` en un lot ; retourne α et φ simulés (N, nf) sur la grille de mesure."""
    nf = d["nf"]
    N, T = len(fen), nf * SUR
    p = {k: jnp.asarray(v, FLOTTANT) for k, v in p0.items()}
    p["V0"], p["kV"] = jnp.asarray(V_REF, FLOTTANT), jnp.asarray(0.0, FLOTTANT)
    c_seq = np.stack([d["c_f"][SUR * i: SUR * i + T] for i in fen], 1)
    g_seq = np.stack([d["g_f"][SUR * i: SUR * i + T] for i in fen], 1)
    i0 = np.array(fen)
    tt0 = E.t_ss(p, jnp.asarray(g_seq[0], FLOTTANT), p["V0"])     # T̃ établi au gaz vu par le moteur
    x0 = tuple(jnp.asarray(v, FLOTTANT) for v in (d["al"][i0], d["va"][i0], d["ph"][i0], d["dph"][i0])) + (tt0,)
    out = jax.jit(E.integrer)(p, x0, jnp.asarray(c_seq, FLOTTANT), jnp.asarray(g_seq, FLOTTANT))
    out = np.asarray(out, float)                       # (T, 5, N) ; ligne j = état au temps tf[début] + (j+1)·h
    # point de mesure k de la fenêtre (temps tg[i0 + k]) = sortie du sous-pas SUR·k − 1 ; k = 0 → état initial
    a_sim = np.concatenate([x0[0][None, :], out[SUR - 1:-1:SUR, 0, :]], 0).T[:, :nf]
    p_sim = np.concatenate([x0[2][None, :], out[SUR - 1:-1:SUR, 2, :]], 0).T[:, :nf]
    return np.asarray(a_sim, float), np.asarray(p_sim, float)


def stats(e):
    e = np.asarray(e)
    if len(e) == 0:
        return None
    return dict(n=int(len(e)), mediane=float(np.median(e)), p90=float(np.percentile(e, 90)), max=float(np.max(e)))


def erreurs(d, fen, a_sim, p_sim):
    """rms α et φ par fenêtre (°), fenêtre près du sommet (bras à moins de 45° du sommet), divergence (|Δα| > 30°)."""
    nf = d["nf"]
    err_a, err_p, haut, diverge = [], [], [], []
    for j, i in enumerate(fen):
        am, pm = d["al"][i:i + nf], d["ph"][i:i + nf]
        ea = a_sim[j] - am
        err_a.append(np.degrees(np.sqrt(np.mean(ea ** 2))))
        err_p.append(np.degrees(np.sqrt(np.mean((p_sim[j] - pm) ** 2))))
        haut.append(bool(np.max(np.abs(np.asarray(E.wrap(am)))) > np.radians(135)))
        diverge.append(bool(np.max(np.abs(ea)) > np.radians(30)))
    return map(np.array, (err_a, err_p, haut, diverge))


def analyser_rejeu(nom, fichier, p0):
    d = preparer_essai(os.path.join(DONNEES, fichier), p0)
    d["fen"] = fenetres(d, d["nf"])                       # fenêtres jointives (comme rejeu.py)
    a_sim, p_sim = rejouer_essai(d, p0, d["fen"])
    err_a, err_p, haut, diverge = erreurs(d, d["fen"], a_sim, p_sim)
    r = dict(fichier=fichier, n_fenetres=int(len(d["fen"])), duree_s=float(d["tg"][-1]),
             zero_codeur=dict(pas_repos=d["pas_repos"], tours_retires=d["n_tours"],
                              alpha_repos_deg=d["a_repos_deg"], alpha_equilibre_attendu_deg=d["a_eq_attendu_deg"]),
             retards_sous_pas=dict(servo=d["nds"], gaz=d["ndg"]),
             rms_alpha_deg=stats(err_a), rms_phi_deg=stats(err_p),
             fenetres_pres_du_sommet=int(haut.sum()), fenetres_divergentes=int(diverge.sum()),
             fenetres_divergentes_pres_du_sommet=int((diverge & haut).sum()))
    if haut.any():
        r["rms_alpha_deg_pompage_seul"] = stats(err_a[~haut])
        r["rms_phi_deg_pompage_seul"] = stats(err_p[~haut])
        r["rms_alpha_deg_pres_du_sommet"] = stats(err_a[haut])
        # peu de fenêtres jointives de pompage pur : on complète par des fenêtres glissantes (départ toutes les 0,25 s)
        fg = fenetres(d, int(round(0.25 / DT)))
        ag, pg = rejouer_essai(d, p0, fg)
        ea_g, ep_g, h_g, _ = erreurs(d, fg, ag, pg)
        r["glissantes_0_25s_pompage_seul"] = dict(rms_alpha_deg=stats(ea_g[~h_g]), rms_phi_deg=stats(ep_g[~h_g]),
                                                  note="fenêtres de 4 s chevauchantes (corrélées), bras jamais à moins de 45° du sommet")
    return r, d, a_sim, p_sim, err_a, haut


def figure_rejeu(nom, d, a_sim, p_sim, err_a, haut, r, zoom):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tg, nf = d["tg"], d["nf"]
    fig = plt.figure(figsize=(18, 13))
    gs = fig.add_gridspec(5, 2, height_ratios=[1, 2, 3, 0.15, 2.6])
    ax = [fig.add_subplot(gs[0, :])]
    ax += [fig.add_subplot(gs[1, :], sharex=ax[0]), fig.add_subplot(gs[2, :], sharex=ax[0])]
    az = [fig.add_subplot(gs[4, 0]), fig.add_subplot(gs[4, 1])]          # zoom : φ et α
    ax[0].plot(tg, d["gz"] * 100, lw=0.6, color="C2")
    ax[0].set_ylabel("gaz ESC (%)")
    ax[1].plot(tg, np.degrees(d["ph"]), lw=1.2, color="0.55", label="φ mesuré (servo)")
    ax[2].plot(tg, np.degrees(d["al"]), lw=1.4, color="0.55", label="α mesuré (codeur)")
    for j, i in enumerate(d["fen"]):
        sl = slice(i, i + nf)
        coul = "C3" if haut[j] else "C0"
        ax[1].plot(tg[sl], np.degrees(p_sim[j]), lw=0.7, color="C1", label="φ simulé (JAX, consigne v<pos>)" if j == 0 else None)
        ax[2].plot(tg[sl], np.degrees(a_sim[j]), lw=0.8, color=coul)
        ax[2].axvline(tg[i], color="0.85", lw=0.5, zorder=0)
        ax[2].text(tg[i] + 0.1, 0.98, f"{err_a[j]:.1f}°", transform=ax[2].get_xaxis_transform(), fontsize=6,
                   va="top", color=coul)
    ax[2].plot([], [], color="C0", label="α simulé (fenêtre de 4 s)")
    if haut.any():
        ax[2].plot([], [], color="C3", label="α simulé, fenêtre près du sommet")
    ra = r["rms_alpha_deg"]
    ax[0].set_title(f"Rejeu JAX de {r['fichier']} — {r['n_fenetres']} fenêtres de 4 s ; "
                    f"rms α médiane {ra['mediane']:.2f}°, 90 % {ra['p90']:.2f}°, max {ra['max']:.1f}° "
                    f"(chiffre au-dessus de chaque fenêtre = rms α)", fontsize=10)
    ax[1].set_ylabel("φ (°)"); ax[1].legend(loc="upper right", fontsize=8)
    ax[2].set_ylabel("α (°)"); ax[2].set_xlabel("t (s)"); ax[2].legend(loc="lower left", fontsize=8)
    if np.ptp(d["al"]) > 4 * np.pi:      # bras qui fait des tours : on borne l'axe pour garder la lisibilité
        lo, hi = np.degrees(d["al"]).min(), np.degrees(d["al"]).max()
        ax[2].set_ylim(lo - 30, hi + 30)
    # zoom sur quelques fenêtres
    z0, z1 = zoom
    m = (tg >= z0) & (tg <= z1)
    az[0].plot(tg[m], np.degrees(d["ph"][m]), lw=1.6, color="0.55", label="mesure")
    az[1].plot(tg[m], np.degrees(d["al"][m]), lw=1.6, color="0.55", label="mesure")
    for j, i in enumerate(d["fen"]):
        sl = slice(i, i + nf)
        if tg[i] < z1 and tg[i + nf - 1] > z0:
            az[0].plot(tg[sl], np.degrees(p_sim[j]), lw=0.9, color="C1")
            az[1].plot(tg[sl], np.degrees(a_sim[j]), lw=0.9, color="C3" if haut[j] else "C0")
            for a in az:
                a.axvline(tg[i], color="0.8", lw=0.6, ls="--")
    az[0].plot([], [], color="C1", label="simulé"); az[1].plot([], [], color="C0", label="simulé")
    az[0].set_xlim(z0, z1); az[1].set_xlim(z0, z1)
    az[0].set_title(f"zoom {z0:.0f}-{z1:.0f} s : φ (°)", fontsize=9); az[1].set_title(f"zoom {z0:.0f}-{z1:.0f} s : α (°)", fontsize=9)
    az[0].set_xlabel("t (s)"); az[1].set_xlabel("t (s)")
    a_m = np.degrees(d["al"][m])
    az[1].set_ylim(a_m.min() - 20, a_m.max() + 20)
    for a in az:
        a.legend(loc="best", fontsize=8)
    for a in list(ax) + az:
        a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(DOSSIER_FIG, f"rejeu_{nom}.png"), dpi=80)
    plt.close(fig)


# =============================================================================================== principal
def main():
    if "--a-seul" in sys.argv:
        res, _ = concordance()
        # même chose avec un frottement sec du servo moins raide (s_eps = 0,05 rad/s) dans les DEUX modèles :
        # avec s_eps nominal, s_F·h/s_eps ≈ 6,6 > 2 → φ̇ oscille d'un sous-pas à l'autre (Euler instable sur ce terme)
        # et cette oscillation amplifie les écarts d'arrondi ; lissé, les deux modèles doivent coïncider exactement.
        res_lisse, _ = concordance(s_eps=0.05)
        print("JSON " + json.dumps(dict(nominal=res, servo_lisse=res_lisse)))
        return
    os.makedirs(DOSSIER_FIG, exist_ok=True)
    os.makedirs(DOSSIER_RES, exist_ok=True)
    print(f"JAX {jax.__version__} sur {jax.devices()[0]} ; précision {'float64' if X64 else 'float32'}")

    pire, ecart = comparer_parametres()
    print(f"\nParamètres env_jax.params_nominaux() vs pendule.Params() : écart relatif max {ecart:.1e} ({pire})")

    print("\n(a) Concordance avec commande.simuler_boucle (sans bruit, sans randomisation, V = 11,7 V)")
    res32, series = concordance()
    # passe float64 dans un sous-processus (le mode x64 se choisit au démarrage de JAX)
    env64 = dict(os.environ, JAX_ENABLE_X64="1")
    sortie = subprocess.run([sys.executable, os.path.abspath(__file__), "--a-seul"], env=env64,
                            capture_output=True, text=True)
    lignes = [l for l in sortie.stdout.splitlines() if l.startswith("JSON ")]
    res64_tout = json.loads(lignes[-1][5:]) if lignes else None
    if res64_tout is None:
        print("  passe float64 en échec :", sortie.stderr[-500:])
    res64 = res64_tout["nominal"] if res64_tout else None
    res64_lisse = res64_tout["servo_lisse"] if res64_tout else None
    for cas in ("pompage", "lqr"):
        r = res32[cas]
        print(f"  {cas:8s} ({r['duree_s']:.0f} s) : |Δα| max = {r['ecart_max_alpha_deg']:.4f}° (float32)"
              + (f", {res64[cas]['ecart_max_alpha_deg']:.1e}° (float64)" if res64 else "")
              + f" ; |Δφ| max = {r['ecart_max_phi_deg']:.4f}° ; |Δφ_cmd| max = {r['ecart_max_cmd_phi_deg']:.4f}°"
              + f" ; α final JAX {r['alpha_final_deg']['jax']:.2f}° / numpy {r['alpha_final_deg']['numpy']:.2f}°")
        if res64:
            print(f"           float64 : trajectoires identiques (< 1e-6) jusqu'au pas {res64[cas]['premier_pas_separe']}"
                  f" ; avec servo lissé (s_eps = 0,05) : |Δα| max = {res64_lisse[cas]['ecart_max_alpha_deg']:.1e}°,"
                  f" séparation au pas {res64_lisse[cas]['premier_pas_separe']}")
    figure_concordance(series, res64)

    print("\n(b) Rejeu des commandes réelles (fenêtres de 4 s depuis l'état mesuré, servo simulé, V = bus mesuré)")
    p0 = dict(E.params_nominaux())
    resb = {}
    essais = (("G", "20261114_145841_aleatoire_G.log", (20.0, 32.0)),
              ("swingup", "20261114_172254_swingup_E110.log", (28.0, 40.0)))
    for nom, fichier, zoom in essais:
        r, d, a_sim, p_sim, err_a, haut = analyser_rejeu(nom, fichier, p0)
        resb[nom] = r
        za = r["zero_codeur"]
        print(f"  {nom} : {r['n_fenetres']} fenêtres sur {r['duree_s']:.0f} s ; codeur au repos {za['pas_repos']:.0f} pas"
              f" → α = {za['alpha_repos_deg']:+.2f}° (équilibre attendu, tête comprise : {za['alpha_equilibre_attendu_deg']:+.2f}°)")
        for cle, lib in (("rms_alpha_deg", "α"), ("rms_phi_deg", "φ"), ("rms_alpha_deg_pompage_seul", "α pompage seul"),
                         ("rms_phi_deg_pompage_seul", "φ pompage seul"), ("rms_alpha_deg_pres_du_sommet", "α près du sommet")):
            if r.get(cle):
                s = r[cle]
                print(f"    rms {lib:18s} : médiane {s['mediane']:.2f}°, 90 % {s['p90']:.2f}°, max {s['max']:.2f}° (n = {s['n']})")
        if r.get("glissantes_0_25s_pompage_seul"):
            g = r["glissantes_0_25s_pompage_seul"]
            if g["rms_alpha_deg"]:
                print(f"    fenêtres glissantes (0,25 s) de pompage seul : rms α médiane {g['rms_alpha_deg']['mediane']:.2f}°,"
                      f" max {g['rms_alpha_deg']['max']:.2f}° ; rms φ médiane {g['rms_phi_deg']['mediane']:.2f}° (n = {g['rms_alpha_deg']['n']})")
        if r["fenetres_pres_du_sommet"]:
            print(f"    fenêtres près du sommet : {r['fenetres_pres_du_sommet']}, dont divergentes (|Δα| > 30°) :"
                  f" {r['fenetres_divergentes_pres_du_sommet']} (boucle ouverte instable au sommet : attendu)")
        print(f"    fenêtres divergentes au total : {r['fenetres_divergentes']}")
        figure_rejeu(nom, d, a_sim, p_sim, err_a, haut, r, zoom)

    resume = dict(date=time.strftime("%Y-%m-%d %H:%M"), jax=jax.__version__,
                  parametres=dict(ecart_relatif_max=ecart, cle=pire),
                  concordance_numpy=dict(float32=res32, float64=res64, float64_servo_lisse_s_eps_0_05=res64_lisse,
                                         objectif_deg=0.1,
                                         lqr_gains=gains_lqr()[0].tolist(),
                                         note="K_lqr_G55 avec gains φ et φ̇ annulés des deux côtés"),
                  rejeu=resb, repere_rejeu_py="~1,2° rms médiane sur G (servo simulé, rejeu.py)",
                  figures=[os.path.join(DOSSIER_FIG, f) for f in ("validation_numpy.png", "rejeu_G.png", "rejeu_swingup.png")])
    chemin = os.path.join(DOSSIER_RES, "validation.json")
    with open(chemin, "w") as f:
        json.dump(resume, f, indent=1, ensure_ascii=False)
    print(f"\nRésumé écrit dans {chemin} :")
    print(json.dumps(resume, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
