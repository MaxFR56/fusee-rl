#!/usr/bin/env python3
"""Évaluations NMPC vs loi faite à la main (pompage + LQR), sur les MÊMES tirages — 15/11/2026.

Boucle fermée : sim/commande.simuler_boucle (frottements exacts, servo saturé et retardé, poussée retardée, codeur et
servo quantifiés, vitesses filtrées, bruit d'accélération 0,3 rad/s²). Tirage i : graine fixe → même « vrai » pendule
(plages de sim/robustesse.py + couple parasite ±0,08 N·m) et même bruit pour les deux lois. Les lois utilisent le
modèle nominal.

Usage : python evaluation.py [N_tirages] [scénario …]   (résultats : resultats/<scénario>.json)
"""
import os, sys, copy, json, time, dataclasses
import multiprocessing as mp
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI); sys.path.insert(0, os.path.join(ICI, "..", "sim"))
import pendule as P            # noqa: E402
import commande as C           # noqa: E402

K_BANC = np.array([[-5.82, -1.11, 0.0, 0.0, 0.057]])          # LQR du banc (sans φ ni φ̇)
K_G35 = np.array([[-10.686, -2.161, 0.0, 0.0, 0.047]])        # essai réel gaz ≤ 35 %
SEQ_CONS = [0, 10, 20, 30, 0, -10, -20, -30, 0]
POUSSEES = [50, 80, 120, 160, 200, 250, 300, 400, 500, 600, 800, 1000]               # ms, tête forcée à ±80° à 55 %
COUPLES = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]                       # N·m pendant 100 ms (poussée au bâton)


# ----------------------------------------------------------------------------------------------- tirages
def tirage(i, rando=os.environ.get("RANDO", "1") == "1"):
    """« Vrai » pendule du tirage i (graine 1114 + i) et générateur du bruit de la simulation."""
    pn = P.Params(); pv = copy.copy(pn)
    rng = np.random.default_rng(1114 + i)
    if rando:
        s = rng.uniform(0.85, 1.15); pv.tk *= s; pv.tc *= s
        pv.CJ *= rng.uniform(0.5, 2.0); pv.bJ *= rng.uniform(0.5, 2.0)
        pv.w02 *= rng.uniform(0.97, 1.03)
        pv.s_td += rng.uniform(0, 0.010); pv.tau_m *= rng.uniform(0.7, 1.3); pv.t_d += rng.uniform(0, 0.01)
        pv.kp *= rng.uniform(0.7, 1.3)
        pv.c_par0 = rng.uniform(-0.08, 0.08) * pn.w02 / pn.mgr        # couple parasite (rad/s²)
    else:
        pv.c_par0 = 0.0
    pv.couple_par = pv.c_par0
    return pv, rng


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


# ----------------------------------------------------------------------------------------------- lois
_SOLVEURS = {}


def nmpc(reglage, **kw):
    import nmpc as N
    if reglage.nom not in _SOLVEURS:
        _SOLVEURS[reglage.nom] = N.construire(reglage, generer=False)[0]
    return N.Nmpc(reglage, _SOLVEURS[reglage.nom], **kw)


def reglages():
    import nmpc as N
    R = N.Reglage
    d = dict(base=R(), gaz35=R(nom="gaz35", g_max=0.35, g_ref=0.35),
             tete30=R(nom="tete30", phi_max=30.0), gaz_seul=R(nom="gaz_seul", gaz_seul=True, g_ref=0.45, w_g=0.3, E_ref=0.95))
    v = json.loads(os.environ.get("VARIANTE", "{}"))     # réglages d'essai : VARIANTE='{"w_E": 50}' (nom suffixé)
    if v:
        import hashlib
        suf = "_v" + hashlib.md5(json.dumps(v, sort_keys=True).encode()).hexdigest()[:6]
        d = {k: dataclasses.replace(r, nom=r.nom + suf, **{a: (tuple(x) if isinstance(x, list) else x) for a, x in v.items()})
             for k, r in d.items()}
    return d


class Enveloppe:
    """Autour d'une loi : poussées logicielles (tête forcée) ou de couple, gaz plafonné, mesures pour les métriques."""

    def __init__(self, loi, pv, poussees=(), couples=(), g_max=0.80, attente=4.0, consigne=None):
        self.loi, self.pv = loi, pv
        self.pous = list(poussees); self.coup = list(couples); self.g_max = g_max; self.attente = attente
        self.consigne = consigne or (lambda t: 0.0)
        self.serie = 0.0; self.t_p = None; self.sg = 1.0; self.ev = []; self.en_cours = None
        self.journal = []

    def __call__(self, t, m, u_prec):
        u, g = self.loi(t, m, u_prec)
        d = wrap(m[0] - np.pi - np.radians(self.consigne(t)))
        self.serie = self.serie + 0.01 if abs(d) < np.radians(10) else 0.0
        if self.ev and self.ev[-1]["recup"] is None:
            self.ev[-1]["dmax"] = max(self.ev[-1].get("dmax", 0.0), float(np.degrees(abs(d))))
        if self.t_p is not None:
            self.dmax_p = max(getattr(self, "dmax_p", 0.0), float(np.degrees(abs(d))))
        # perturbation en cours ?
        if self.t_p is not None:
            dur, kind = self.en_cours
            if t - self.t_p < dur:
                if kind == "tete":
                    u, g = self.sg * np.radians(80), 0.55
                    if hasattr(self.loi, "forcer"): self.loi.forcer(u, g)
                else:
                    self.pv.couple_par = self.pv.c_par0 + self.sg * self.amp * self.pv.w02 / self.pv.mgr
            else:
                self.pv.couple_par = self.pv.c_par0
                self.ev.append(dict(t=self.t_p, kind=kind, val=self.val, recup=None, dmax=getattr(self, "dmax_p", 0.0)))
                self.t_p = None; self.sg = -self.sg; self.dmax_p = 0.0
                self.serie = 0.0
        elif self.serie >= self.attente and (self.pous or self.coup) and (not self.ev or self.ev[-1]["recup"] is not None):
            if self.pous:
                self.val = self.pous.pop(0); self.en_cours = (self.val / 1000, "tete")
            else:
                self.val = self.amp = self.coup.pop(0); self.en_cours = (0.1, "couple")
            self.t_p = t; self.serie = 0.0
        if self.ev and self.ev[-1]["recup"] is None and self.t_p is None and self.serie >= 2.0:
            self.ev[-1]["recup"] = t - 2.0 - self.ev[-1]["t"]        # revenu et resté 2 s à moins de 10°
        return u, float(min(g, self.g_max))


class LoiRL:
    """Politique PPO de rl_jax (numpy, lecture seule) branchée sur simuler_boucle : mêmes mesures que le banc."""

    def __init__(self, chemin, consigne=None):
        sys.path.insert(0, os.path.join(ICI, "..", "rl_jax"))
        from politique_numpy import Politique
        self.pol = Politique(chemin); self.pol.reinit()
        self.consigne = consigne or (lambda t: 0.0)
        self.prec = (0.0, 0.0); self.t_bascule = None; self.t_calc = []

    def forcer(self, u, g):
        self.prec = (u, g)

    def __call__(self, t, m, u_prec):
        t0 = time.perf_counter()
        dref = np.radians(self.consigne(t))
        u, g = self.pol.commande(m[0], m[1], m[2], self.prec[0], self.prec[1], dref)
        self.t_calc.append(time.perf_counter() - t0)
        if self.t_bascule is None and abs(wrap(m[0] - np.pi)) < np.radians(10) and abs(m[1]) < 2.0:
            self.t_bascule = t
        self.prec = (u, g)
        return u, g


def loi_main(sc, pn):
    """Loi faite à la main correspondant au scénario."""
    if sc in ("montee", "tenue", "poussees", "couples", "tete30"):
        kw = dict(phimax=30) if sc == "tete30" else {}
        return C.SwingUpCapture(pn, K_BANC, G_p=0.45, G0=0.55, E_ref=1.10, seuil=20, vmax=4, **kw)
    if sc == "gaz35":
        return C.SwingUpCapture(pn, K_G35, G_p=0.35, G0=0.35, E_ref=1.05, seuil=10, vmax=2)
    if sc.startswith("retard"):
        n = int(sc[6:]) // 10
        A, B, _ = C.lineariser(pn, 0.55)
        Kn = C.lqr_retard_n(A, B, np.diag([100, 1, 0.1, 0.001]), np.array([[10]]), n)
        Kn[0, 2:4] = 0.0
        return C.LQRRetard(pn, Kn, n, G_p=0.45, G0=0.55, E_ref=1.05, seuil=12, vmax=2.5)
    if sc == "gaz_seul":
        return C.GazSeul(pn, delta_eq=np.radians(20))
    if sc == "consignes":
        import pickle
        tab = pickle.load(open(os.path.join(ICI, "..", "sim", "params", "table_consignes.pkl"), "rb"))
        return C.TenueAngle(pn, tab, lambda t: 0.0, G_p=0.45, G0=0.55, E_ref=1.10, seuil=20, vmax=4)
    raise ValueError(sc)


# ----------------------------------------------------------------------------------------------- scénarios
SCEN = {   # durée (s), départ, retard (pas), tête maxi (°), consigne
    "montee": dict(T=20.0), "tenue": dict(T=10.0, depart="sommet"),
    "poussees": dict(T=110.0, depart="sommet"), "pc": dict(T=30.0, depart="sommet"), "couples": dict(T=100.0, depart="sommet"),
    "consignes": dict(T=60.0), "retard50": dict(T=25.0, retard=5), "retard80": dict(T=25.0, retard=8),
    "retard100": dict(T=25.0, retard=10), "wifi": dict(T=25.0), "wifi_couples": dict(T=100.0, depart="sommet"), "gaz_seul": dict(T=30.0, umax=90.0), "gaz35": dict(T=30.0), "tete30": dict(T=25.0, umax=30.0),
}


def episode(args):
    """Un épisode : (scénario, loi 'main'|'nmpc', tirage) → métriques."""
    sc, qui, i = args
    cfg = SCEN[sc]
    pv, rng = tirage(i)
    pn = P.Params()
    T, retard, umax = cfg["T"], cfg.get("retard", 0), cfg.get("umax", 80.0)
    sommet = cfg.get("depart") == "sommet"
    G0 = 0.55 if sommet else 0.0
    if sommet:
        d0 = rng.uniform(-8, 8); v0 = rng.uniform(-0.3, 0.3)
        x0 = (np.pi + np.radians(d0), v0, 0.0, 0.0, pv.t_ss(0.55, 11.7))
    elif sc == "gaz_seul":
        x0 = (0.0, 0.0, np.pi / 2, 0.0, 0.0)
    else:
        x0 = (0.0, 0.0, 0.0, 0.0, 0.0)
    dref_fn = lambda t: 0.0
    if sc == "gaz_seul": dref_fn = lambda t: 20.0
    R = reglages()
    if qui == "rl":
        if sc == "gaz_seul":
            raise ValueError("RL : pas de politique « gaz seul »")
        loi = LoiRL(os.path.join(ICI, "..", "rl_jax", "politique_consigne.npz" if sc == "consignes" else "politique.npz"))
        loi.prec = (0.0, G0)
        if sc == "consignes":
            loi.consigne = lambda t: (SEQ_CONS[min(int((t - loi.t_bascule - 3) // 5), len(SEQ_CONS) - 1)]
                                      if loi.t_bascule and t > loi.t_bascule + 3 else 0.0)
        dref_fn = loi.consigne
    elif qui == "main":
        loi = loi_main(sc, pn)
        if sc == "consignes":
            loi.consigne = lambda t: (SEQ_CONS[min(int((t - loi.t_bascule - 3) // 5), len(SEQ_CONS) - 1)]
                                      if loi.t_bascule and t > loi.t_bascule + 3 else 0)
            dref_fn = lambda t: loi.consigne(t) if loi.mode == "lqr" else loi.consigne(t)
    else:
        r = {"gaz35": R["gaz35"], "tete30": R["tete30"], "gaz_seul": R["gaz_seul"]}.get(sc, R["base"])
        r = dataclasses.replace(r, retard=retard)
        loi = nmpc(r, g_init=G0)
        if sc.startswith("wifi"):      # NMPC déporté, Pi en relais (relais_wifi.py)
            import relais_wifi as W
            loi = W.RelaisWifi(loi, W.Lien(np.random.default_rng(5000 + i), taux_coupure=float(os.environ.get("COUPURES", 0.2))),
                               repli_lqr=os.environ.get("REPLI", "1") == "1")
        if sc == "gaz_seul":
            loi.consigne = dref_fn
        if sc == "consignes":
            def cons(t, loi=loi):
                tb = loi.t_bascule
                return SEQ_CONS[min(int((t - tb - 3) // 5), len(SEQ_CONS) - 1)] if tb and t > tb + 3 else 0.0
            loi.consigne = cons; loi.apercu = True
        dref_fn = loi.consigne
    env = Enveloppe(loi, pv, poussees=POUSSEES if sc == "poussees" else ([50, 80, 120, 50, 80, 120] if sc == "pc" else ()), couples=COUPLES if sc in ("couples", "wifi_couples") else (),
                    g_max=0.35 if sc == "gaz35" else 0.80, consigne=dref_fn)
    t0 = time.perf_counter()
    o = C.simuler_boucle(pv, None, G0, x0, T=T, loi=env, bruit=0.3, rng=rng, retard=retard, umax=umax)
    duree = time.perf_counter() - t0
    o = o[::20]                                               # 100 Hz
    t = o[:, 0]
    dref = np.array([dref_fn(tt) for tt in t])
    d = np.degrees(wrap(o[:, 1] - np.pi - np.radians(dref)))
    ad = np.abs(d); fin = t > T - 3
    ok = bool(ad[fin].max() < 5) and not bool((np.abs(o[:, 2]) > np.radians(900)).any())
    # temps de montée : 1er instant à partir duquel |δ| < 10° pendant 2 s
    dans = ad < 10; tm = None; c = 0
    for k in range(len(t)):
        c = c + 1 if dans[k] else 0
        if c == 200: tm = float(t[k - 199]); break
    res = dict(sc=sc, qui=qui, i=i, ok=ok, t_montee=tm, rms_fin=float(np.sqrt((d[fin] ** 2).mean())),
               max_fin=float(ad[fin].max()), gaz_moy=float(o[:, 6].mean()), v_max=float(np.degrees(np.abs(o[:, 2]).max())),
               duree_sim=duree)
    if qui in ("nmpc", "rl"):
        res.update(t_calc_med=float(np.median(loi.t_calc)), t_calc_p99=float(np.percentile(loi.t_calc, 99)),
                   t_calc_max=float(np.max(loi.t_calc)))
        if hasattr(loi, "n_repli"): res["n_repli"] = loi.n_repli
        if qui == "nmpc":
            res["echecs_qp"] = int(sum(s not in (0, 2, -1) for s in loi.statuts))
    if sc in ("poussees", "couples", "wifi_couples", "pc"):
        evs = env.ev
        res["evenements"] = evs
        rec = [e["val"] for e in evs if e["recup"] is not None]
        # poussée maxi rattrapée : la plus grande dont on est revenu et resté 2 s à 10° (les suivantes comprises)
        res["poussee_max"] = max(rec) if rec else 0.0
        # sans repomper : rattrapée sans que le bras passe sous l'horizontale (|δ| < 90°)
        sr = [e["val"] for e in evs if e["recup"] is not None and e.get("dmax", 0) < 90]
        res["poussee_max_sans_repomper"] = max(sr) if sr else 0.0
        res["n_poussees"] = len(evs)
    if sc == "consignes":
        tb = loi.t_bascule
        errs = []
        if tb is not None:
            for k, s_ in enumerate(SEQ_CONS):
                m_ = (t > tb + 3 + 5 * k + 2.5) & (t < tb + 3 + 5 * k + 3.8)   # avant l'anticipation du palier suivant
                if m_.any(): errs.append(float(np.sqrt(((np.degrees(wrap(o[m_, 1] - np.pi)) - s_) ** 2).mean())))
        res["err_consignes"] = errs
        seq_fin = (tb is not None) and (tb + 3 + 5 * len(SEQ_CONS) <= T)
        ok_seq = tb is not None and len(errs) == len(SEQ_CONS) and max(errs) < 3.0
        res["ok"] = bool(ok_seq and seq_fin)
    if i == 0:   # trace complète du tirage 0 (figures)
        os.makedirs(os.path.join(ICI, "traces"), exist_ok=True)
        np.savez_compressed(os.path.join(ICI, "traces", f"{sc}_{qui}.npz"), o=o, dref=dref)
    return res


def lancer(scens, n, qui=("main", "nmpc"), proc=8):
    jobs = [(sc, q, i) for sc in scens for q in qui for i in range(n)
            if not (q == "rl" and sc == "gaz_seul") and not (q != "nmpc" and sc.startswith("wifi"))]
    os.makedirs(os.path.join(ICI, "resultats"), exist_ok=True)
    with mp.get_context("fork").Pool(proc) as pool:
        out = []
        for k, r in enumerate(pool.imap_unordered(episode, jobs)):
            out.append(r)
            print(f"[{k+1}/{len(jobs)}] {r['sc']:9s} {r['qui']:4s} #{r['i']:2d} {'OK ' if r['ok'] else 'ÉCHEC'} "
                  f"montée {r['t_montee']} rms {r['rms_fin']:.2f}° gaz {r['gaz_moy']:.2f}", flush=True)
    suf = os.environ.get("SUFFIXE", "")
    for sc in scens:
        json.dump([r for r in out if r["sc"] == sc], open(os.path.join(ICI, "resultats", f"{sc}{suf}.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    scens = sys.argv[2:] or list(SCEN)
    qui = tuple(os.environ.get("QUI", "main,nmpc").split(","))
    lancer(scens, n, qui, proc=int(os.environ.get("PROC", 8)))
