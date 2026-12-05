#!/usr/bin/env python3
"""Interface ctypes du NMPC en C (nmpc_core.c + solveur acados généré) — 15/11/2026.

Numpy + ctypes seulement (tourne sur le Pi). Même interface « loi » que ../nmpc/nmpc.Nmpc pour la simulation :
    loi = NmpcC("build/c25", retard=0, split=True, g_init=0.0)
    phi_cmd, gaz = loi(t, mesure, u_prec)       # mesure = (α, α̇, φ, φ̇) ; une fois par pas de 10 ms
    loi.preparer()                               # RTI découpé : après l'envoi de la commande (sinon inutile)
Sur le banc : out = loi.pas(t, mesure, dref) → tableau (voir nmpc_core.c : φ_cmd, gaz, statut, t_solveur, genre, …,
t_total en [14]) ; loi.forcer(u, g) si la commande réellement envoyée diffère (plafond, poussée forcée, rampes).
"""
import os, json, ctypes, time
import numpy as np
BANC_DIR = os.path.expanduser(os.environ.get("BANC_DIR", "~"))   # dossier de travail sur le Pi du banc (tables, journaux)
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)

_LIBS = {}


def _silence():
    """acados écrit ses messages (échecs du QP) sur le descripteur 1 : on le redirige vers /dev/null et Python garde une
    copie de la vraie sortie (NMPC_SILENCE=0 pour tout voir)."""
    import sys
    if getattr(_silence, "fait", False): return
    sys.stdout.flush()
    vrai = os.dup(1); nul = os.open(os.devnull, os.O_WRONLY); os.dup2(nul, 1)
    sys.stdout = os.fdopen(vrai, "w", buffering=1)
    _silence.fait = True


if os.environ.get("NMPC_SILENCE", "1") == "1":
    _silence()
for _d in (os.environ.get("ACADOS_LIB", ""), os.path.join(BANC_DIR, "nmpc_pi/acados/lib"),
           os.path.join(PENDULE_RL, "nmpc/_acados/lib")):
    if _d and os.path.exists(os.path.join(_d, "libacados.so")):
        for _l in ("libblasfeo.so", "libhpipm.so", "libacados.so"):
            ctypes.CDLL(os.path.join(_d, _l), mode=ctypes.RTLD_GLOBAL)
        break
DP = ctypes.POINTER(ctypes.c_double)


def _ptr(a):
    return a.ctypes.data_as(DP)


class NmpcC:
    def __init__(self, rep, retard=0, split=False, g_init=0.0, tt_init=-1.0, consigne=None, d_estime=True, **reg):
        rep = os.path.abspath(rep)
        self.cfg = json.load(open(os.path.join(rep, "config.json")))
        r = dict(self.cfg["reglage"]); r.update(reg)
        self.r = r
        if rep not in _LIBS:
            _LIBS[rep] = ctypes.CDLL(os.path.join(rep, "libnmpc.so"))
            L = _LIBS[rep]
            for f in ("nmpc_reset", "nmpc_forcer", "nmpc_push"): getattr(L, f).argtypes = [ctypes.c_double, ctypes.c_double]
            L.nmpc_init.argtypes = [DP, ctypes.c_int]; L.nmpc_init.restype = ctypes.c_int
            L.nmpc_step.argtypes = [ctypes.c_double, DP, ctypes.c_double, DP]
            L.nmpc_decide.argtypes = [ctypes.c_double, ctypes.c_double, DP]
            L.nmpc_observe.argtypes = [DP]; L.nmpc_set_hist.argtypes = [DP]; L.nmpc_etat.argtypes = [DP]
            L.nmpc_preparer.argtypes = [ctypes.c_double]; L.nmpc_preparer.restype = ctypes.c_double
            L.nmpc_plan.argtypes = [DP, ctypes.c_int]; L.nmpc_plan.restype = ctypes.c_int
            L.nmpc_set_nr.argtypes = [ctypes.c_int]; L.nmpc_set_shift.argtypes = [ctypes.c_int]
            L.nmpc_tss_c.argtypes = [ctypes.c_double]; L.nmpc_tss_c.restype = ctypes.c_double
        self.L = L = _LIBS[rep]
        self.N = self.cfg["N"]; self.nr = 2 + retard; self.split = split
        c = [self.N, r["n_fin"], self.nr, int(r["gaz_seul"]), r["n_froid"], r["max_iter"], np.radians(r["phi_max"]),
             r["g_max"], r["g_ref"], r["g_dem"], r["E_dem"], np.radians(r["bascule"][0]), np.radians(r["bascule"][1]),
             r["w_E"], r["w_E_loin"], r["E_ref"], r["w_a"], r["w_a_loin"], r["w_v"], r["w_v_loin"], self.cfg["w02"],
             int(d_estime), *self.cfg["La"], *self.cfg["Lp"], int(split), *self.cfg["ts"]]
        self._c = np.array(c, float)
        st = L.nmpc_init(_ptr(self._c), len(c))
        if st: raise RuntimeError(f"nmpc_init : {st}")
        L.nmpc_reset(g_init, tt_init)
        self.consigne = consigne or (lambda t: 0.0)
        self.out = np.zeros(16); self._m = np.zeros(4)
        self.t_calc, self.t_solve, self.t_prep, self.statuts, self.genres, self.journal = [], [], [], [], [], []
        self.t_bascule = None; self.k = 0

    # ---------------------------------------------------------------- banc
    def pas(self, t, m, dref=0.0):
        self._m[:] = m
        self.L.nmpc_step(t, _ptr(self._m), dref, _ptr(self.out))
        return self.out

    def preparer(self, dref=0.0):
        return self.L.nmpc_preparer(dref)

    def forcer(self, u, g):
        self.L.nmpc_forcer(u, g)

    def plan(self, n):
        c = np.zeros(2 * n); k = self.L.nmpc_plan(_ptr(c), n)
        return c[:2 * k].reshape(-1, 2)

    def etat(self):
        x = np.zeros(6); self.L.nmpc_etat(_ptr(x)); return x

    # ---------------------------------------------------------------- simulation (interface simuler_boucle)
    def __call__(self, t, m, u_prec):
        t0 = time.perf_counter()
        dref = np.radians(self.consigne(t))
        o = self.pas(t, m, dref)
        phic, g = float(o[0]), float(o[1])
        self.t_calc.append(time.perf_counter() - t0); self.statuts.append(int(o[2])); self.genres.append(int(o[4]))
        if o[4] != 2: self.t_solve.append(float(o[3]))
        if self.split:
            self.t_prep.append(self.preparer(dref))
        d = (m[0] - np.pi - dref + np.pi) % (2 * np.pi) - np.pi
        if self.t_bascule is None and abs(d) < np.radians(10) and abs(m[1]) < 2.0:
            self.t_bascule = t
        self.k += 1
        return phic, g
