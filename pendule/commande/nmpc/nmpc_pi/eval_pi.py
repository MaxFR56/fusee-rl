#!/usr/bin/env python3
"""NMPC léger (C, plafond 65 %) contre RL banc (politique_banc_gaz50) et loi à la main, en simulation — 15/11/2026.

Mêmes tirages, scénarios et enveloppe que ../nmpc/evaluation.py (copie adaptée de episode()), avec :
  - NMPC = nmpc_c.NmpcC (code C du Pi) ; réglage choisi par PI_BUILD (build/c25 …), RTI découpé si SPLIT=1 ;
  - RL = ../rl_banc/politique_banc_gaz50.npz, gaz_max 0,65 (comme `POLITIQUE=… GAZMAX=0.65` au banc) ;
  - gaz plafonné à 65 % pour toutes les lois (PLAFOND) ;
  - énergie électrique (modèle moteur de rl_banc/energie_ref.py, + courant d'accélération du rotor) et contrôle du bus
    (rl_banc/bus_modele.py : V < 10,3 V ou décrochage de la LRS) calculés après coup sur la trajectoire.
Usage : python eval_pi.py N scénario… (QUI=nmpc,rl,main ; PROC ; SUFFIXE) → resultats/<scénario><SUFFIXE>.json
"""
import os, sys, json, time, dataclasses
import multiprocessing as mp
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI); sys.path.insert(0, os.path.join(ICI, "..", "nmpc")); sys.path.insert(0, os.path.join(ICI, "..", "sim"))
import pendule as P            # noqa: E402
import commande as C           # noqa: E402
import evaluation as E         # noqa: E402  (../nmpc, lecture seule)

PLAFOND = float(os.environ.get("PLAFOND", "0.65"))
BUILD = os.environ.get("PI_BUILD", "build/c25")
SPLIT = os.environ.get("SPLIT", "1") == "1"
POL_RL = os.environ.get("POL_RL", os.path.join(ICI, "..", "rl_banc", "politique_banc_gaz50.npz"))
# énergie (rl_banc/energie_ref.py) et bus (rl_banc/bus_modele.py)
R_EFF, KT_M, KQ, Q0, KTH, J_R = 0.11, 5.0e-3, 1.62e-8, 0.010, 1.57e-6, 8.6e-6
BUS = dict(V0=11.931, R_s=0.1057, I_k=10.5, k_lim=1.0, I_cont=9.0, Q_max=0.08)

SCEN = dict(E.SCEN)
SCEN.update({"retard120": dict(T=25.0, retard=12), "retard150": dict(T=25.0, retard=15)})


def bilan(o, p, dt=0.0005):
    """Puissance électrique (W) et bus le long de la trajectoire (o à 0,5 ms : t, α, α̇, φ, φ̇, T̃, gaz)."""
    T = np.maximum(o[:, 5], 0.0) * p.mgr
    om = np.sqrt(T / KTH)
    omd = np.gradient(om, dt)
    on = o[:, 6] > 1e-3
    I = np.where(on, (Q0 + KQ * om * om + J_R * np.maximum(omd, 0.0)) / KT_M, 0.0)
    pm = R_EFF * I * I + KT_M * om * I
    ps = 11.5 * 0.020 * np.abs(o[:, 4])
    Pt = pm + ps
    V = np.full(len(Pt), BUS["V0"])
    for _ in range(3):
        Ib = Pt / V
        V = BUS["V0"] - BUS["R_s"] * Ib - BUS["k_lim"] * np.maximum(Ib - BUS["I_k"], 0.0)
    # filtre des capacités (3 ms) puis surcharge prolongée
    a = dt / 0.003; Vf = V.copy()
    for k in range(1, len(V)): Vf[k] = Vf[k - 1] + a * (V[k] - Vf[k - 1])
    q = 0.0; qm = 0.0
    for k in range(len(Ib)):
        q = max(q + (Ib[k] - BUS["I_cont"]) * dt, 0.0); qm = max(qm, q)
    return Pt, float(Vf.min()), float(Ib.max()), bool(Vf.min() < 10.3 or qm > BUS["Q_max"])


class LoiRLBanc(E.LoiRL):
    def __init__(self, chemin=None, consigne=None):
        sys.path.insert(0, os.path.join(ICI, "..", "rl_banc"))
        import importlib.util
        spec = importlib.util.spec_from_file_location("pol_banc", os.path.join(ICI, "..", "rl_banc", "politique_numpy.py"))
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        self.pol = m.Politique(POL_RL, gaz_max=PLAFOND); self.pol.reinit()
        self.consigne = consigne or (lambda t: 0.0)
        self.prec = (0.0, 0.0); self.t_bascule = None; self.t_calc = []


def build_pour(sc):
    b = {"gaz35": BUILD + "_gaz35", "tete30": BUILD + "_tete30"}.get(sc, BUILD)
    return os.path.join(ICI, b)


def loi_nmpc(sc, retard, G0):
    from nmpc_c import NmpcC
    return NmpcC(build_pour(sc), retard=retard, split=SPLIT, g_init=G0)


def episode(args):
    sc, qui, i = args
    cfg = SCEN[sc]
    pv, rng = E.tirage(i)
    pn = P.Params()
    T, retard, umax = cfg["T"], cfg.get("retard", 0), cfg.get("umax", 80.0)
    sommet = cfg.get("depart") == "sommet"
    G0 = 0.55 if sommet else 0.0
    if sommet:
        d0 = rng.uniform(-8, 8); v0 = rng.uniform(-0.3, 0.3)
        x0 = (np.pi + np.radians(d0), v0, 0.0, 0.0, pv.t_ss(0.55, 11.7))
    else:
        x0 = (0.0, 0.0, 0.0, 0.0, 0.0)
    if qui == "rl":
        loi = LoiRLBanc(); loi.prec = (0.0, G0)
    elif qui == "main":
        loi = E.loi_main(sc if sc in ("montee", "tenue", "poussees", "couples", "tete30", "gaz35") or sc.startswith("retard") else "montee", pn)
    else:
        loi = loi_nmpc(sc, retard, G0)
    g_max = min(0.35 if sc == "gaz35" else 0.80, PLAFOND)
    env = E.Enveloppe(loi, pv, poussees=E.POUSSEES if sc == "poussees" else (), couples=E.COUPLES if sc == "couples" else (),
                      g_max=g_max)
    t0 = time.perf_counter()
    o = C.simuler_boucle(pv, None, G0, x0, T=T, loi=env, bruit=0.3, rng=rng, retard=retard, umax=umax)
    duree = time.perf_counter() - t0
    Pt, vmin, imax, viol = bilan(o, pv)
    o2 = o[::20]; t = o2[:, 0]
    d = np.degrees(E.wrap(o2[:, 1] - np.pi)); ad = np.abs(d); fin = t > T - 3
    ok = bool(ad[fin].max() < 5) and not bool((np.abs(o2[:, 2]) > np.radians(900)).any())
    dans = ad < 10; tm = None; c = 0
    for k in range(len(t)):
        c = c + 1 if dans[k] else 0
        if c == 200: tm = float(t[k - 199]); break
    P20 = Pt[::20]
    res = dict(sc=sc, qui=qui, i=i, ok=ok, t_montee=tm, rms_fin=float(np.sqrt((d[fin] ** 2).mean())), max_fin=float(ad[fin].max()),
               gaz_moy=float(o2[:, 6].mean()), v_max=float(np.degrees(np.abs(o2[:, 2]).max())), duree_sim=duree,
               E_montee=float(P20[t < tm].sum() * 0.01) if tm else None, P_tenue=float(P20[fin].mean()),
               E_tot=float(P20.sum() * 0.01), V_min=vmin, I_max=imax, bus_viol=viol)
    if qui in ("nmpc", "rl"):
        res.update(t_calc_med=float(np.median(loi.t_calc)), t_calc_p99=float(np.percentile(loi.t_calc, 99)))
        if qui == "nmpc":
            res["echecs_qp"] = int(sum(g >= 10 for g in loi.genres))
    if sc in ("poussees", "couples"):
        evs = env.ev
        res["evenements"] = evs
        rec = [e["val"] for e in evs if e["recup"] is not None]
        res["poussee_max"] = max(rec) if rec else 0.0
        sr = [e["val"] for e in evs if e["recup"] is not None and e.get("dmax", 0) < 90]
        res["poussee_max_sans_repomper"] = max(sr) if sr else 0.0
    if i == 0:
        os.makedirs(os.path.join(ICI, "traces"), exist_ok=True)
        np.savez_compressed(os.path.join(ICI, "traces", f"{sc}_{qui}{os.environ.get('SUFFIXE', '')}.npz"), o=o2, P=P20)
    return res


def lancer(scens, n, qui, proc=8):
    jobs = [(sc, q, i) for sc in scens for q in qui for i in range(n)]
    os.makedirs(os.path.join(ICI, "resultats"), exist_ok=True)
    out = []
    with mp.get_context("fork").Pool(proc, maxtasksperchild=4) as pool:
        fut = [(j, pool.apply_async(episode, (j,))) for j in jobs]
        for k, (j, f) in enumerate(fut):
            try:
                r = f.get(timeout=900)
            except mp.TimeoutError:          # solveur bloqué (cf. essais) : compté en échec
                r = dict(sc=j[0], qui=j[1], i=j[2], ok=False, t_montee=None, rms_fin=float("nan"), gaz_moy=float("nan"),
                         E_montee=None, bus_viol=False, bloque=True)
            out.append(r)
            print(f"[{k+1}/{len(jobs)}] {r['sc']:9s} {r['qui']:4s} #{r['i']:2d} {'OK ' if r['ok'] else 'ÉCHEC'} montée {r['t_montee']} "
                  f"rms {r['rms_fin']:.2f}° gaz {r['gaz_moy']:.2f} E {r['E_montee']} bus {'VIOL' if r['bus_viol'] else 'ok'}", flush=True)
    suf = os.environ.get("SUFFIXE", "")
    for sc in scens:
        json.dump([r for r in out if r["sc"] == sc], open(os.path.join(ICI, "resultats", f"{sc}{suf}.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    scens = sys.argv[2:] or ["montee"]
    qui = tuple(os.environ.get("QUI", "nmpc,rl").split(","))
    lancer(scens, n, qui, proc=int(os.environ.get("PROC", 8)))
