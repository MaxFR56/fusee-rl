#!/usr/bin/env python3
"""NMPC déporté sur le PC de calcul, Pi en relais, sur le lien VPN longue distance — simulation (15/11/2026).

Protocole (tick j = 10 ms du Pi) :
  Pi, à chaque tick j : applique la commande du plan reçu le plus récent qui couvre j (plan = commandes datées en ticks
    absolus) ; si aucun plan ne couvre j ou si le plan est trop vieux (j − k_mesure > AGE_MAX), REPLI local : LQR du banc
    si |δ| < 30°, sinon politique RL du banc (politique_banc_gaz50). Puis envoie (j, mesure, commandes appliquées).
  PC de calcul, à l'arrivée d'un paquet k : observateur jusqu'à k avec les commandes réellement appliquées (rapportées),
    puis prédiction jusqu'au tick s = k + A (A = avance, estimée en ligne : quantile Q des RTT observés en ticks + 2)
    avec les commandes que le Pi appliquera (plans déjà envoyés), résolution du NMPC (code C du Pi, nmpc_c) pour
    l'état prédit, envoi du plan (commandes de s à s + horizon).
Lien : RTT mesurés (mesure_rtt.py, 100 Hz, PC de calcul → Pi), rejoués dans l'ordre à partir d'un décalage aléatoire,
moitié à l'aller, moitié au retour ; paquets perdus = perdus. Le PC de calcul n'a pas l'horloge du Pi : l'avance A est
estimée à partir des accusés de réception des plans.
Usage : python deporte.py N scénario… (DEP_BUILD, RTT=resultats/rtt_a.npy, AGE_MAX ticks, QUANT) → resultats/dep_<scén><SUFFIXE>.json
"""
import os, sys, json, time, importlib.util
import multiprocessing as mp
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI); sys.path.insert(0, os.path.join(ICI, "..", "nmpc")); sys.path.insert(0, os.path.join(ICI, "..", "sim"))
import pendule as P            # noqa: E402
import commande as C           # noqa: E402
import evaluation as E         # noqa: E402
import eval_pi as EP           # noqa: E402
from nmpc_c import NmpcC       # noqa: E402

TS = 0.01
K_BANC = np.array([-5.82, -1.11, 0.057])
BUILD = os.environ.get("DEP_BUILD", "build/c25h")
AGE_MAX = int(os.environ.get("AGE_MAX", "60"))          # ticks : au-delà, repli local
QUANT = float(os.environ.get("QUANT", "0.9"))
RTT = np.load(os.path.join(ICI, os.environ.get("RTT", "resultats/rtt_a.npy")))[:, 1]
RTT_FIXE = os.environ.get("RTT_FIXE")                    # essai : RTT constant (s) au lieu des mesures
# MODE=pi : NMPC asynchrone SUR LE PI (autre cœur) : pas de lien, mais temps de calcul tiré d'une loi log-normale
# (CALC_MED, CALC_P99 en s, mesurés sur le Pi) ; un seul calcul à la fois (le suivant part sur le paquet le plus récent)
MODE = os.environ.get("MODE", "vpn")
CALC_MED = float(os.environ.get("CALC_MED", "0.03")); CALC_P99 = float(os.environ.get("CALC_P99", "0.07"))
CALC_SIG = np.log(CALC_P99 / CALC_MED) / 2.326


def charger_rl():
    spec = importlib.util.spec_from_file_location("pol_banc", os.path.join(ICI, "..", "rl_banc", "politique_numpy.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.Politique(EP.POL_RL, gaz_max=EP.PLAFOND)


class Lien:
    def __init__(self, rng):
        self.off = int(rng.integers(0, len(RTT)))

    def rtt(self, k):
        if MODE == "pi": return 0.0
        if RTT_FIXE: return float(RTT_FIXE)
        return RTT[(self.off + k) % len(RTT)]


class Deporte:
    """Loi pour simuler_boucle : le Pi (relais) + le PC de calcul (NMPC) + le lien."""

    def __init__(self, rng, G0=0.0):
        self.lien = Lien(rng)
        self.n = NmpcC(BUILD, split=False, g_init=G0)
        self.rl = charger_rl(); self.rl.reinit()
        self.G0 = G0
        self.app = {}                              # tick → commande appliquée par le Pi
        self.att_ws = []                           # paquets en vol vers le PC de calcul : (arrivée, k, mesure)
        self.att_pi = []                           # plans en vol vers le Pi : (arrivée, k_mesure, s, cmds)
        self.plans = []                            # plans reçus par le Pi : (k_mesure, s, cmds, tick de réception)
        self.envoyes = []                          # plans envoyés (vue PC de calcul) : (s, cmds)
        self.k_obs = None                          # dernier tick observé par le PC de calcul
        self.rtt_vus = []                          # RTT estimés (ticks) depuis les accusés
        self.acks = []                             # (arrivée ws, k_mesure du plan, tick de réception au Pi)
        self.s_prec = None
        self.n_repli = 0; self.n_rl = 0; self.t_bascule = None; self.t_calc = []; self.age = []; self.avance = []
        self.statuts = []
        self.t_libre = 0.0; self.rng_calc = np.random.default_rng(int(rng.integers(1 << 30)))

    def forcer(self, u, g):
        self.app[self.k] = (u, g)

    def _cmd(self, j):
        return self.app.get(j, (0.0, self.G0))

    def _cmd_prevue(self, j):
        """Commande que le Pi appliquera au tick j (vue PC de calcul) : rapportée si connue, sinon plan le plus récent."""
        if self.k_obs is not None and j <= self.k_obs:
            return self._cmd(j)
        for s, cmds in reversed(self.envoyes):
            if s <= j < s + len(cmds): return cmds[j - s]
        return self._cmd(self.k_obs) if self.k_obs is not None else (0.0, self.G0)

    def _hist(self, debut, n):
        h = np.zeros(2 * n)
        for i in range(n):
            u, g = self._cmd_prevue(debut + i); h[2 * i] = u; h[2 * i + 1] = g
        return h

    def _pc_calcul(self, t):
        if t < self.t_libre - 1e-9: return                                  # calcul précédent pas fini
        prets = sorted([p for p in self.att_ws if p[0] <= t], key=lambda p: p[1])
        if not prets: return
        self.att_ws = [p for p in self.att_ws if p[0] > t]
        # accusés de réception des plans → RTT en ticks (le Pi les renvoie dans ses paquets)
        for a in [a for a in self.acks if a[0] <= t]:
            self.rtt_vus.append(a[2] - a[1])
        self.acks = [a for a in self.acks if a[0] > t]
        n = self.n; L = n.L
        t0 = time.perf_counter()
        for (_, k, m) in prets:
            if self.k_obs is not None and k <= self.k_obs: continue       # paquet en retard : ignoré
            if self.k_obs is not None:
                for j in range(self.k_obs + 1, k):                         # paquets perdus : prédiction seule
                    L.nmpc_set_nr(2); L.nmpc_set_hist(EP_ptr(self._hist(j - 3, 3))); L.nmpc_propager()
            L.nmpc_set_nr(2); h = self._hist(k - 3, 3); L.nmpc_set_hist(EP_ptr(h))
            n._m[:] = m; L.nmpc_observe(EP_ptr(n._m))
            self.k_obs = k
        k = self.k_obs
        rv = self.rtt_vus[-300:]
        A = int(np.ceil(np.quantile(rv, QUANT))) + 2 if len(rv) >= 5 else (4 if MODE == "pi" else 16)
        A = min(A, 36)
        s = k + A
        nr = s - k + 2
        L.nmpc_set_nr(nr); L.nmpc_set_hist(EP_ptr(self._hist(k - 3, nr + 1)))
        L.nmpc_set_shift(max(1, s - self.s_prec) if self.s_prec is not None else 1); self.s_prec = s
        out = n.out
        L.nmpc_decide(s * TS, 0.0, EP_ptr(out))
        self.statuts.append(int(out[2]))
        cmds = [(float(out[0]), float(out[1]))]
        if out[4] != 2:
            pl = n.plan(120)
            if len(pl) > 1: cmds = [tuple(map(float, c)) for c in pl]; cmds[0] = (float(out[0]), float(out[1]))
        else:
            cmds = cmds * 5
        calc = time.perf_counter() - t0
        if MODE == "pi": calc = CALC_MED * float(np.exp(CALC_SIG * self.rng_calc.standard_normal()))
        self.t_libre = t + calc
        self.t_calc.append(calc); self.avance.append(A)
        self.envoyes.append((s, cmds)); self.envoyes = self.envoyes[-40:]
        ta = t + calc + 0.5 * self.lien.rtt(int(round(t / TS)))
        if np.isfinite(ta): self.att_pi.append((ta, k, s, cmds))

    def __call__(self, t, m, u_prec):
        k = int(round(t / TS)); self.k = k
        # 1) PC de calcul : paquets arrivés (simulée entre deux ticks du Pi)
        self._pc_calcul(t)
        # 2) Pi : plans arrivés
        for p in [p for p in self.att_pi if p[0] <= t]:
            self.plans.append((p[1], p[2], p[3], k))
            r = self.lien.rtt(k)                                    # accusé de réception (dans le paquet suivant)
            if np.isfinite(r): self.acks.append((t + 0.5 * r, p[1], k))
        self.att_pi = [p for p in self.att_pi if p[0] > t]
        self.plans = sorted(self.plans, key=lambda p: p[1])[-20:]
        d = E.wrap(m[0] - np.pi)
        u = None
        for km, s, cmds, _ in reversed(self.plans):
            if s <= k < s + len(cmds) and k - km <= AGE_MAX:
                u = cmds[k - s]; self.age.append(k - km); break
        if u is None:
            self.n_repli += 1
            up, gp = self._cmd(k - 1)
            if abs(d) < np.radians(30):
                u = (float(np.clip(-(K_BANC @ np.array([d, m[1], up])), -np.radians(80), np.radians(80))), 0.55)
                self.rl.integ = 0.0
            else:
                self.n_rl += 1
                u = self.rl.commande(m[0], m[1], m[2], up, gp)
        self.app[k] = (float(u[0]), float(u[1]))
        # 3) Pi : paquet (mesure + commandes appliquées) vers le PC de calcul
        r = self.lien.rtt(k)
        if np.isfinite(r): self.att_ws.append((t + 0.5 * r, k, np.array(m, float)))
        if self.t_bascule is None and abs(d) < np.radians(10) and abs(m[1]) < 2.0: self.t_bascule = t
        return self.app[k]


def EP_ptr(a):
    import ctypes
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def episode(args):
    sc, i = args
    cfg = EP.SCEN[sc]
    pv, rng = E.tirage(i)
    T = cfg["T"]; sommet = cfg.get("depart") == "sommet"
    G0 = 0.55 if sommet else 0.0
    if sommet:
        d0 = rng.uniform(-8, 8); v0 = rng.uniform(-0.3, 0.3)
        x0 = (np.pi + np.radians(d0), v0, 0.0, 0.0, pv.t_ss(0.55, 11.7))
    else:
        x0 = (0.0, 0.0, 0.0, 0.0, 0.0)
    loi = Deporte(np.random.default_rng(7000 + i), G0)
    env = E.Enveloppe(loi, pv, poussees=E.POUSSEES if sc == "poussees" else (), couples=E.COUPLES if sc == "couples" else (), g_max=EP.PLAFOND)
    o = C.simuler_boucle(pv, None, G0, x0, T=T, loi=env, bruit=0.3, rng=rng)
    Pt, vmin, imax, viol = EP.bilan(o, pv)
    o2 = o[::20]; t = o2[:, 0]
    d = np.degrees(E.wrap(o2[:, 1] - np.pi)); ad = np.abs(d); fin = t > T - 3
    ok = bool(ad[fin].max() < 5) and not bool((np.abs(o2[:, 2]) > np.radians(900)).any())
    dans = ad < 10; tm = None; c = 0
    for k in range(len(t)):
        c = c + 1 if dans[k] else 0
        if c == 200: tm = float(t[k - 199]); break
    P20 = Pt[::20]
    res = dict(sc=sc, qui="deporte", i=i, ok=ok, t_montee=tm, rms_fin=float(np.sqrt((d[fin] ** 2).mean())), max_fin=float(ad[fin].max()),
               gaz_moy=float(o2[:, 6].mean()), E_montee=float(P20[t < tm].sum() * 0.01) if tm else None, P_tenue=float(P20[fin].mean()),
               bus_viol=viol, repli_s=loi.n_repli * TS, repli_rl_s=loi.n_rl * TS, age_med_ms=float(np.median(loi.age) * 10) if loi.age else None,
               avance_med=float(np.median(loi.avance)) if loi.avance else None, t_calc_med=float(np.median(loi.t_calc)) if loi.t_calc else None,
               echecs_qp=int(sum(s not in (0, 2, -1) for s in loi.statuts)))
    if sc in ("poussees", "couples"):
        evs = env.ev; res["evenements"] = evs
        rec = [e["val"] for e in evs if e["recup"] is not None]; res["poussee_max"] = max(rec) if rec else 0.0
        sr = [e["val"] for e in evs if e["recup"] is not None and e.get("dmax", 0) < 90]
        res["poussee_max_sans_repomper"] = max(sr) if sr else 0.0
    if i == 0:
        os.makedirs(os.path.join(ICI, "traces"), exist_ok=True)
        np.savez_compressed(os.path.join(ICI, "traces", f"dep_{sc}{os.environ.get('SUFFIXE', '')}.npz"), o=o2)
    return res


if __name__ == "__main__":
    n = int(sys.argv[1]); scens = sys.argv[2:] or ["montee"]
    jobs = [(sc, i) for sc in scens for i in range(n)]
    out = []
    with mp.get_context("fork").Pool(int(os.environ.get("PROC", 8)), maxtasksperchild=4) as pool:
        fut = [(j, pool.apply_async(episode, (j,))) for j in jobs]
        for k, (j, f) in enumerate(fut):
            try:
                r = f.get(timeout=900)
            except mp.TimeoutError:
                r = dict(sc=j[0], qui="deporte", i=j[1], ok=False, t_montee=None, rms_fin=float("nan"), repli_s=0, repli_rl_s=0,
                         age_med_ms=None, avance_med=None, gaz_moy=float("nan"), bloque=True)
            out.append(r)
            print(f"[{k+1}/{len(jobs)}] {r['sc']} #{r['i']} {'OK ' if r['ok'] else 'ÉCHEC'} montée {r['t_montee']} rms {r['rms_fin']:.2f}° "
                  f"repli {r['repli_s']:.2f} s (RL {r['repli_rl_s']:.2f}) âge {r['age_med_ms']} ms avance {r['avance_med']}", flush=True)
    suf = os.environ.get("SUFFIXE", "")
    for sc in scens:
        json.dump([r for r in out if r["sc"] == sc], open(os.path.join(ICI, "resultats", f"dep_{MODE}_{sc}{suf}.json"), "w"), indent=1)
