"""Évaluation commune (ligne de base et politiques RL) sur les MÊMES tirages : montée, rattrapage après poussée,
fonctionnement continu avec poussées aléatoires, consignes. Métriques calculées en ligne (pas de grosses trajectoires).

Un contrôleur est un couple (init(n) -> état interne, f(état interne, état env) -> (état interne, cmd (N,2) = φ_cmd rad, gaz)).
"""
import functools
import jax
import jax.numpy as jnp
import numpy as np
import env_jax as E

N_TRACE = 8   # environnements dont on garde la trajectoire complète (figures)


def etat_sommet(key, n, cfg, G0=0.55):
    """Départ tenu au sommet : α = π, poussée établie à G0, tête dans l'axe."""
    s = E.reset(key, n, cfg)
    p = s.p
    a = jnp.full((n,), jnp.pi); g = jnp.full((n,), G0)
    tt = E.t_ss(p, g, p["V0"] - p["kV"] * g * g)
    x = (a, jnp.zeros(n), jnp.zeros(n), jnp.zeros(n), tt)
    am = jnp.round((a + p["biais_a"]) / E.QA) * E.QA
    return s._replace(x=x, gz=g, hgaz=jnp.tile(g[:, None], (1, 4)), u_prec=jnp.stack([jnp.zeros(n), g], -1), am=am)


@functools.partial(jax.jit, static_argnames=("cfg", "ctrl", "n_pas", "k_fin"))
def derouler(s0, c0, cfg, ctrl, n_pas, k_poussee=-1, k_fin=300):
    """Déroule n_pas décisions. Métriques par environnement :
    t_montee : 1er instant à partir duquel |δ| < 10° pendant 2 s (s, inf si jamais) ;
    max_fin, rms_fin : |δ| max et rms sur les k_fin derniers pas ; gaz_moy ; arret ;
    max_apres : |δ| max après le pas k_poussee ; tenu : fraction du temps à |δ| < 5°."""
    n = s0.k.shape[0]
    def corps(car, k):
        s, c, m = car
        c, cmd = ctrl(c, s)
        u_av = s.u_prec
        s, cmd = E.avancer(s, cmd, cfg)
        d = jnp.abs(E.wrap(s.x[0] - jnp.pi - s.dref))
        dans = (d < np.radians(10)) & ~s.arret
        serie = jnp.where(dans, m["serie"] + 1, 0)
        t_m = jnp.where((serie == 200) & jnp.isinf(m["t_montee"]), (k - 199) * E.TS, m["t_montee"])
        fin = k >= n_pas - k_fin
        m = dict(serie=serie, t_montee=t_m,
                 max_fin=jnp.where(fin, jnp.maximum(m["max_fin"], d), m["max_fin"]),
                 sq_fin=m["sq_fin"] + jnp.where(fin, d * d, 0.0),
                 gaz=m["gaz"] + cmd[:, 1],
                 dphi2=m["dphi2"] + jnp.where(fin, (cmd[:, 0] - u_av[:, 0]) ** 2, 0.0),
                 dgaz2=m["dgaz2"] + jnp.where(fin, (cmd[:, 1] - u_av[:, 1]) ** 2, 0.0),
                 max_apres=jnp.where(k > k_poussee, jnp.maximum(m["max_apres"], d), m["max_apres"]),
                 tenu=m["tenu"] + (d < np.radians(5)) * (~s.arret))
        trace = jnp.stack([s.x[0][:N_TRACE], s.x[1][:N_TRACE], s.x[2][:N_TRACE], cmd[:N_TRACE, 0], cmd[:N_TRACE, 1],
                           s.dref[:N_TRACE]], 0)
        return (s, c, m), trace
    z = jnp.zeros(n)
    m0 = dict(serie=jnp.zeros(n, jnp.int32), t_montee=jnp.full((n,), jnp.inf), max_fin=z, sq_fin=z, gaz=z, dphi2=z, dgaz2=z,
              max_apres=z, tenu=z)
    (s, c, m), tr = jax.lax.scan(corps, (s0, c0, m0), jnp.arange(n_pas))
    res = dict(t_montee=m["t_montee"], max_fin=m["max_fin"], rms_fin=jnp.sqrt(m["sq_fin"] / k_fin),
               gaz_moy=m["gaz"] / n_pas, dphi_rms=jnp.sqrt(m["dphi2"] / k_fin), dgaz_rms=jnp.sqrt(m["dgaz2"] / k_fin), arret=s.arret, max_apres=m["max_apres"], tenu=m["tenu"] / n_pas)
    return res, tr


def _f_politique(c, s):
    import reseau
    return c, E.action_vers_commande(reseau.acteur(c, E.observer(s)))


def ctrl_politique(params):
    """Contrôleur à partir d'une politique (moyenne de la gaussienne, déterministe). Les paramètres passent dans l'état
    interne : pas de recompilation d'une évaluation à l'autre."""
    return (lambda n: params), _f_politique


# ----------------------------------------------------------------------------------------------- scénarios
def scen_montee(ctrl, n=4096, seed=1115, T=20.0, rando=1.0, bruit=1.0):
    """Départ au repos en bas, randomisation complète, sans poussée. Succès : |δ| < 5° sur les 3 dernières s, sans arrêt."""
    cfg = E.Config(rando=rando, bruit=bruit, init="bas", T_ep=1e9)
    s0 = E.reset(jax.random.PRNGKey(seed), n, cfg)
    init, f = ctrl
    res, tr = derouler(s0, init(n), cfg, f, int(T / E.TS))
    res = {k: np.asarray(v) for k, v in res.items()}
    ok = (res["max_fin"] < np.radians(5)) & ~res["arret"]
    return dict(reussite=float(ok.mean()), t_montee_med=float(np.median(res["t_montee"][ok])) if ok.any() else None,
                t_montee_p90=float(np.percentile(res["t_montee"][ok], 90)) if ok.any() else None,
                ecart_tenue_rms_deg=float(np.degrees(np.median(res["rms_fin"][ok]))) if ok.any() else None,
                gaz_moy_pct=float(100 * res["gaz_moy"].mean()), arrets=float(res["arret"].mean()),
                agitation_dphi_rms_deg=float(np.degrees(np.median(res["dphi_rms"][ok]))) if ok.any() else None,
                agitation_dgaz_rms_pct=float(100 * np.median(res["dgaz_rms"][ok])) if ok.any() else None), np.asarray(tr)


def scen_poussee(ctrl, amps=np.arange(0.0, 4.01, 0.2), duree=0.1, n_par=512, seed=1116, T=15.0, t_p=3.0):
    """Départ tenu au sommet ; une poussée (couple amps N·m pendant duree s, signe aléatoire) à t_p.
    Rattrapé : |δ| < 5° sur les 2 dernières s, sans arrêt. Sans sortie : |δ| < 30° après la poussée (pas de repompage)."""
    cfg = E.Config(rando=1.0, bruit=1.0, T_ep=1e9)
    na = len(amps); n = na * n_par
    key = jax.random.PRNGKey(seed)
    s0 = etat_sommet(key, n, cfg)
    sg = jnp.where(jax.random.bernoulli(jax.random.fold_in(key, 3), 0.5, (n,)), 1.0, -1.0)
    amp = jnp.repeat(jnp.asarray(amps, jnp.float32), n_par) * sg
    s0 = s0._replace(p_t0=jnp.full((n,), int(t_p / E.H), jnp.int32), p_dur=jnp.full((n,), int(round(duree / E.H)), jnp.int32),
                     p_amp=amp * s0.p["w02"] / s0.p["mgr"])
    init, f = ctrl
    res, tr = derouler(s0, init(n), cfg, f, int(T / E.TS), k_poussee=int(t_p / E.TS), k_fin=200)
    res = {k: np.asarray(v).reshape(na, n_par) for k, v in res.items()}
    ok = (res["max_fin"] < np.radians(5)) & ~res["arret"]
    sans = ok & (res["max_apres"] < np.radians(30))
    def maxi(taux, s=0.9):
        bons = np.where(taux >= s)[0]
        # plus grande amplitude telle que toutes les amplitudes inférieures passent aussi le seuil
        i = 0
        while i < na and taux[i] >= s:
            i += 1
        return float(amps[i - 1]) if i > 0 else 0.0
    return dict(amps=list(map(float, amps)), duree=duree, rattrape=ok.mean(1).tolist(), sans_sortie=sans.mean(1).tolist(),
                maxi_rattrape_90=maxi(ok.mean(1)), maxi_sans_sortie_90=maxi(sans.mean(1)),
                impulsion_maxi_90_Nms=maxi(ok.mean(1)) * duree), np.asarray(tr)


def scen_continu(ctrl, n=2048, seed=1117, T=60.0, poussee_max=2.0, periode=4.0):
    """Depuis le bas, 60 s, poussées aléatoires (0-poussee_max N·m, 20-200 ms, toutes les ~4 s) : fraction du temps tenu."""
    cfg = E.Config(rando=1.0, bruit=1.0, init="bas", poussee_max=poussee_max, poussee_periode=periode, T_ep=1e9)
    s0 = E.reset(jax.random.PRNGKey(seed), n, cfg)
    init, f = ctrl
    res, tr = derouler(s0, init(n), cfg, f, int(T / E.TS))
    res = {k: np.asarray(v) for k, v in res.items()}
    return dict(poussee_max=poussee_max, tenu_moy=float(res["tenu"].mean()), arrets=float(res["arret"].mean()),
                gaz_moy_pct=float(100 * res["gaz_moy"].mean())), np.asarray(tr)


def scen_consigne(ctrl, n=2048, seed=1118, T=40.0):
    """Montée puis consignes aléatoires dans ±30° (changements toutes les 3-6 s, rampe 20 °/s) : |δ − δ_ref|."""
    cfg = E.Config(rando=1.0, bruit=1.0, init="bas", consigne=True, T_ep=1e9)
    s0 = E.reset(jax.random.PRNGKey(seed), n, cfg)
    s0 = s0._replace(k_cons=jnp.full((n,), 1000, jnp.int32), dcible=jnp.zeros(n))   # 10 s pour monter avant la 1re consigne
    init, f = ctrl
    res, tr = derouler(s0, init(n), cfg, f, int(T / E.TS), k_fin=3000)
    res = {k: np.asarray(v) for k, v in res.items()}
    return dict(tenu_moy=float(res["tenu"].mean()), rms_suivi_deg_med=float(np.degrees(np.median(res["rms_fin"]))),
                arrets=float(res["arret"].mean())), np.asarray(tr)
