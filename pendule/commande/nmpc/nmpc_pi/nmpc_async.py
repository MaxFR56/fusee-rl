#!/usr/bin/env python3
"""NMPC asynchrone sur le Pi : le solveur tourne dans un AUTRE processus (cœur 3) et renvoie des plans datés — 15/11/2026.

Pourquoi : sur le Pi Zero 2 W, une décision NMPC (acados, 25 nœuds, RTI complet) prend 17 ms en médiane, 65-90 ms au
99e centile, jusqu'à 0,4 s (mesuré) : impossible dans la boucle de 10 ms. La boucle du banc reste à 100 Hz et
applique le plan le plus récent ; le NMPC prédit l'état à l'instant où son plan servira (avance A estimée en ligne).

Côté boucle (swingup_nmpc.py) :
    pl = Planificateur(build)            # lance le processus
    pl.envoyer(k, mesure, u_app, g_app)  # à chaque tick : mesure du tick k et commande RÉELLEMENT envoyée au tick k
    cmd, age = pl.commande(k)            # commande du plan pour le tick k (None si aucun plan valable) ; non bloquant
    pl.vivant(k) → False si le processus ne répond plus (bloqué) : il est alors tué et relancé (repli entre-temps)
Protocole interne (même logique que deporte.py, validée en simulation) : le processus lit tous les ticks reçus,
fait avancer l'observateur avec les commandes réellement appliquées, prédit jusqu'à s = k + A avec les commandes que
la boucle appliquera (ses plans précédents), résout, renvoie (k, s, commandes à 10 ms jusqu'au bout de l'horizon, durée).
"""
import os, sys, time, ctypes
import multiprocessing as mp
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
TS = 0.01


def _p(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _travail(rep, conn, g_init, opts):
    """Processus du solveur."""
    try:
        os.sched_setaffinity(0, {opts.get("coeur", 3)})
    except Exception:
        pass
    sys.path.insert(0, ICI)
    from nmpc_c import NmpcC
    n = NmpcC(rep, split=False, g_init=g_init, **opts.get("reglage", {}))
    L = n.L
    app = {}; k_obs = None; envoyes = []; rtt = []; s_prec = None

    def prevue(j):
        if k_obs is not None and j <= k_obs: return app.get(j, (0.0, g_init))
        for s, cmds in reversed(envoyes):
            if s <= j < s + len(cmds): return cmds[j - s]
        return app.get(k_obs, (0.0, g_init)) if k_obs is not None else (0.0, g_init)

    def hist(debut, m):
        h = np.zeros(2 * m)
        for i in range(m): h[2 * i], h[2 * i + 1] = prevue(debut + i)
        return h

    while True:
        msgs = [conn.recv()]
        while conn.poll(): msgs.append(conn.recv())
        if any(x is None for x in msgs): return
        mes = []
        for x in msgs:
            if x[0] == "m":                       # ("m", k, mesure, u_app, g_app)
                _, k, m, u, g = x; app[k] = (u, g); mes.append((k, m))
            elif x[0] == "ack":                   # ("ack", k_mesure_du_plan, tick de réception)
                rtt.append(x[2] - x[1]); rtt = rtt[-200:]
        if not mes: continue
        t0 = time.perf_counter()
        for k, m in sorted(mes, key=lambda y: y[0]):
            if k_obs is not None and k <= k_obs: continue
            if k_obs is not None and k - k_obs > 20:      # interruption (NMPC_MODES=lqr, sortie…) : observateur réinitialisé
                L.nmpc_reset(app[k][1], -1.0); k_obs = None; s_prec = None
            if k_obs is not None:
                for j in range(k_obs + 1, k):     # tick manquant : prédiction seule
                    L.nmpc_set_nr(2); L.nmpc_set_hist(_p(hist(j - 3, 3))); L.nmpc_propager()
            L.nmpc_set_nr(2); L.nmpc_set_hist(_p(hist(k - 3, 3)))
            n._m[:] = m; L.nmpc_observe(_p(n._m)); k_obs = k
        k = k_obs
        A = int(np.ceil(np.quantile(rtt, 0.9))) + 2 if len(rtt) >= 5 else 4
        A = max(2, min(A, 30)); s = k + A
        nr = s - k + 2
        L.nmpc_set_nr(nr); L.nmpc_set_hist(_p(hist(k - 3, nr + 1)))
        L.nmpc_set_shift(max(1, s - s_prec) if s_prec is not None else 1); s_prec = s
        out = n.out
        L.nmpc_decide(s * TS, 0.0, _p(out))
        cmds = [(float(out[0]), float(out[1]))]
        if out[4] != 2:
            pl = n.plan(60)
            if len(pl) > 1: cmds = [tuple(map(float, c)) for c in pl]; cmds[0] = (float(out[0]), float(out[1]))
        else:
            cmds = cmds * 3                        # coup de démarrage : commande tenue 30 ms
        envoyes.append((s, cmds)); envoyes = envoyes[-30:]
        conn.send((k, s, cmds, time.perf_counter() - t0, int(out[4]), int(out[2]), float(out[6]), A))


class Planificateur:
    def __init__(self, rep, g_init=0.0, age_max=30, garde=0.5, **opts):
        self.rep, self.g_init, self.age_max, self.garde, self.opts = rep, g_init, age_max, garde, opts
        self.plans = []; self.dernier = None; self.n_relance = 0; self.journal = []
        self._lancer()

    def _lancer(self):
        ctx = mp.get_context("fork")
        self.conn, c2 = ctx.Pipe()
        self.proc = ctx.Process(target=_travail, args=(self.rep, c2, self.g_init, self.opts), daemon=True)
        self.proc.start(); self.t_envoi_attente = None; self.plans = []

    def envoyer(self, k, m, u, g):
        try:
            self.conn.send(("m", k, tuple(float(x) for x in m), float(u), float(g)))
        except (BrokenPipeError, OSError):
            pass
        if self.t_envoi_attente is None: self.t_envoi_attente = time.perf_counter()

    def _lire(self, k):
        try:
            while self.conn.poll():
                p = self.conn.recv()
                self.plans.append(p); self.plans = self.plans[-8:]; self.dernier = p
                self.t_envoi_attente = None
                self.conn.send(("ack", p[0], k))
        except (EOFError, OSError):
            pass

    def commande(self, k):
        """(commande du plan pour le tick k, âge en ticks, plan) ou (None, None, None)."""
        self._lire(k)
        for p in reversed(sorted(self.plans, key=lambda x: x[1])):
            km, s, cmds = p[0], p[1], p[2]
            if s <= k < s + len(cmds) and k - km <= self.age_max:
                return cmds[k - s], k - km, p
        return None, None, None

    def vivant(self, k):
        """Chien de garde : pas de plan depuis `garde` s alors que des mesures attendent → processus tué et relancé."""
        if self.t_envoi_attente is not None and time.perf_counter() - self.t_envoi_attente > self.garde:
            try:
                self.proc.kill(); self.proc.join(0.2)
            except Exception:
                pass
            self.n_relance += 1; self.journal.append((k, "relance"))
            self._lancer()
            return False
        return True

    def fermer(self):
        try:
            self.conn.send(None); self.proc.join(0.5)
        except Exception:
            pass
        if self.proc.is_alive(): self.proc.kill()
