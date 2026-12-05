#!/usr/bin/env python3
"""NMPC du pendule RL (acados, SQP temps réel) — 15/11/2026.

Problème résolu toutes les 10 ms :
  min  Σ_k Δt_k·‖y(x_k, u_k) − y_ref‖²_W + ‖y_N(x_N) − y_ref,N‖²_W_N
  s.c. x_{k+1} = F_{Δt_k}(x_k, u_k)          (modèle lissé de modele_casadi.py, RK4 à 5 ms)
       0 ≤ gaz ≤ g_max, |φ_cmd| ≤ φ_max, |φ| ≤ 80°, |α̇| ≤ 13 rad/s (souples)
       |ω_s²(φ_cmd − φ) − γw| ≤ A, |ω_s²(φ_cmd − φ) − (γ+β)w| ≤ A_i   (saturations du servo, souples)
  y = (sin((α − π − δ_ref)/2), α̇, φ, φ_cmd − φ, gaz − g_ref, √w_E·(E − E_ref))
  1 − cos e = 2 sin²(e/2) : coût périodique en α, forme moindres carrés (Gauss-Newton).
Horizon non uniforme : 10 nœuds de 10 ms puis des nœuds de 30 ms (1,0 s par défaut).

Autour du solveur (classe Nmpc, interface « loi » de sim/commande.simuler_boucle) :
  - observateur : prédiction par le modèle + correction sur les angles quantifiés (gains de Kalman stationnaires),
    accélération parasite d estimée (commande sans biais : couple parasite, poussée fausse) ;
  - retards : commande décidée en k appliquée en k+1 (+ n pas ajoutés) puis ≈ 10 ms de servo / poussée →
    le NMPC part de l'état PRÉDIT en k+2+n avec les commandes déjà envoyées (prédiction sur le retard) ;
  - démarrage à chaud : trajectoire précédente décalée de 10 ms (interpolée sur la grille non uniforme).
"""
import os, sys, time, json
from dataclasses import dataclass, field, asdict
import numpy as np
import casadi as ca
from scipy.linalg import solve_discrete_are

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI); sys.path.insert(0, os.path.join(ICI, "..", "sim"))
os.environ.setdefault("ACADOS_SOURCE_DIR", os.path.join(ICI, "_acados"))
import ctypes                  # noqa: E402  bibliothèques acados chargées d'avance (LD_LIBRARY_PATH inutile)
for _l in ("libblasfeo.so", "libhpipm.so", "libacados.so"):
    ctypes.CDLL(os.path.join(ICI, "_acados", "lib", _l), mode=ctypes.RTLD_GLOBAL)
import modele_casadi as M      # noqa: E402
import pendule as P            # noqa: E402

TS = 0.01


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


NP = 9                         # paramètres : d, s_T, V, δ_ref, w_E, E_ref, g_ref, w_a, w_v (poids changés en ligne)


@dataclass(frozen=True)
class Reglage:
    nom: str = "base"
    n_fin: int = 10                 # nœuds de 10 ms en tête d'horizon
    n_gros: int = 30                # nœuds de dt_gros ensuite
    dt_gros: float = 0.03
    w_a: float = 400.0              # poids de l'écart angulaire (sur sin(e/2) : ≈ 100 sur e)
    w_v: float = 1.0
    w_phi: float = 0.5
    w_du: float = 0.5               # φ_cmd − φ (effort du servo)
    w_g: float = 1.0                # (gaz − g_ref)²
    w_dg: float = 0.01              # ġ² (s⁻²)
    g_ref: float = 0.55             # gaz de référence (la poussée n'agit qu'avec la tête inclinée : sans référence, le
                                    # problème linéarisé autour de φ = 0 voit le gaz inutile et le coupe)
    w_E: float = 20.0               # énergie (montée) ; 0 = sans terme d'énergie
    E_ref: float = 1.05             # énergie visée loin du sommet
    w_E_loin: float = 100.0
    w_a_loin: float = 2.0
    w_v_loin: float = 0.01
    bascule: tuple = (40.0, 60.0)   # |δ| (°) : passage au coût complet / retour au coût d'énergie
    w_term: float = 5.0             # facteur du coût terminal
    g_max: float = 0.80
    phi_max: float = 80.0           # degrés
    gaz_seul: bool = False          # tête fixée à +90°
    n_froid: int = 4                # itérations supplémentaires après un départ à froid
    g_dem: float = 0.0              # gaz du coup de démarrage (0 = g_ref)
    E_dem: float = 0.1              # énergie sous laquelle on donne le coup de démarrage
    max_iter: int = 1               # 1 = SQP temps réel ; >1 = SQP à quelques itérations
    hpipm: str = "ROBUST"
    cond_N: int = 0
    lm: float = 1e-3                # régularisation de Levenberg-Marquardt
    retard: int = 0                 # pas de 10 ms ajoutés (connus du NMPC)

    @property
    def horizon(self):
        return self.n_fin * TS + self.n_gros * self.dt_gros


def _ocp(r: Reglage, p):
    """OCP acados. État augmenté du gaz commandé g (entrée = sa dérivée ġ, bornée par les rampes du firmware :
    +5 ‰/ms, −15 ‰/ms) : le gaz ne peut plus battre 0/80 % d'un pas à l'autre et la consommation est lissée."""
    from acados_template import AcadosOcp, AcadosModel
    x5, u2, par, xdot5, _ = M.dynamique(p, exact=False)
    f5 = ca.Function("f5", [x5, u2, par], [xdot5])
    x = ca.SX.sym("x", 6); u = ca.SX.sym("u", 2); pp = ca.SX.sym("pp", NP)
    xdot = ca.vertcat(f5(x[:5], ca.vertcat(u[0], x[5]), pp[:3]), u[1])
    m = AcadosModel(); m.name = "pendule_" + r.nom
    m.x, m.u, m.p, m.f_expl_expr = x, u, pp, xdot
    xd = ca.SX.sym("xd", 6); m.xdot = xd; m.f_impl_expr = xd - xdot
    a, v, phi, g = x[0], x[1], x[2], x[5]
    e = a - np.pi - pp[3]
    E = M.energie(p, a, v)
    y = ca.vertcat(ca.sqrt(pp[7]) * ca.sin(e / 2), ca.sqrt(pp[8]) * v, phi, u[0] - phi, g - pp[6], u[1], ca.sqrt(pp[4]) * (E - pp[5]))
    ye = ca.vertcat(ca.sqrt(pp[7]) * ca.sin(e / 2), ca.sqrt(pp[8]) * v, phi, ca.sqrt(pp[4]) * (E - pp[5]))
    m.cost_y_expr, m.cost_y_expr_e = y, ye
    ocp = AcadosOcp(); ocp.model = m
    N = r.n_fin + r.n_gros
    so = ocp.solver_options
    so.N_horizon = N
    ts = np.r_[np.full(r.n_fin, TS), np.full(r.n_gros, r.dt_gros)]
    so.time_steps = ts; so.tf = float(ts.sum())
    so.sim_method_num_steps = np.maximum(1, np.round(ts / 0.005)).astype(int)
    so.sim_method_num_stages = 4; so.integrator_type = "ERK"
    ocp.cost.cost_type = ocp.cost.cost_type_e = "NONLINEAR_LS"
    wphi, wdu = (0.0, 0.0) if r.gaz_seul else (r.w_phi, r.w_du)
    ocp.cost.W = np.diag([1.0, 1.0, wphi, wdu, r.w_g, r.w_dg, 1.0]); ocp.cost.yref = np.zeros(7)
    ocp.cost.W_e = r.w_term * np.diag([1.0, 1.0, wphi, 1.0]) * 0.1; ocp.cost.yref_e = np.zeros(4)
    ocp.parameter_values = np.array([0.0, 1.0, 11.7, 0.0, r.w_E, r.E_ref, r.g_ref, r.w_a, r.w_v])
    c = ocp.constraints
    ph = np.radians(r.phi_max)
    lo = np.pi / 2 if r.gaz_seul else -ph; hi = np.pi / 2 if r.gaz_seul else ph
    c.lbu, c.ubu, c.idxbu = np.array([lo, -15.0]), np.array([hi, 5.0]), np.array([0, 1])
    c.x0 = np.zeros(6)
    # bornes d'état souples : vitesse du bras, tête, gaz
    phx = 2.0 if r.gaz_seul else M.PHI_MAX
    c.lbx, c.ubx, c.idxbx = np.array([-13.0, -phx, 0.0]), np.array([13.0, phx, r.g_max]), np.array([1, 2, 5])
    c.idxsbx = np.array([0, 1, 2])
    c.lbx_e, c.ubx_e, c.idxbx_e, c.idxsbx_e = c.lbx.copy(), c.ubx.copy(), c.idxbx.copy(), c.idxsbx.copy()
    sx = np.array([1e2, 1e2, 1e3])                      # pénalités (L1) par unité : rad/s, rad, fraction de gaz
    if not r.gaz_seul:   # saturations du servo : C x + D u (souples)
        c.C = np.array([[0, 0, -p.s_ws ** 2, -p.s_g, 0, 0], [0, 0, -p.s_ws ** 2, -(p.s_g + p.s_b), 0, 0]])
        c.D = np.array([[p.s_ws ** 2, 0], [p.s_ws ** 2, 0]])
        c.lg, c.ug = np.array([-p.s_A, -p.s_Ai]), np.array([p.s_A, p.s_Ai])
        c.idxsg = np.array([0, 1]); sg = np.array([1e-1, 1e-1])
    else:
        sg = np.zeros(0)
    z = np.r_[sx, sg]
    ocp.cost.zl = ocp.cost.zu = 10.0 * z; ocp.cost.Zl = ocp.cost.Zu = z ** 2 / 10
    ocp.cost.zl_e = ocp.cost.zu_e = 10.0 * sx; ocp.cost.Zl_e = ocp.cost.Zu_e = sx ** 2 / 10
    if len(sg):          # nœud 0 : x fixé, seules les contraintes du servo restent
        ocp.cost.zl_0 = ocp.cost.zu_0 = 10.0 * sg; ocp.cost.Zl_0 = ocp.cost.Zu_0 = sg ** 2 / 10
    so.qp_solver = "PARTIAL_CONDENSING_HPIPM"; so.qp_solver_cond_N = r.cond_N or max(5, N // 4)
    so.hessian_approx = "GAUSS_NEWTON"
    so.nlp_solver_type = "SQP_RTI" if r.max_iter == 1 else "SQP"
    if r.max_iter > 1:
        so.nlp_solver_max_iter = r.max_iter; so.tol = 1e-4
    so.levenberg_marquardt = r.lm
    so.qp_solver_iter_max = 100
    so.hpipm_mode = r.hpipm
    so.print_level = 0
    ocp.code_gen_options.code_export_directory = os.path.join(ICI, "build", r.nom, "c_generated_code")
    ocp.code_gen_options.json_file = "acados_ocp.json"
    return ocp


def construire(r: Reglage, p=None, generer=True):
    """Génère et compile le solveur (generer=True) ou recharge le code déjà compilé (processus de calcul)."""
    from acados_template import AcadosOcpSolver
    p = p or P.Params()
    os.makedirs(os.path.join(ICI, "build", r.nom), exist_ok=True)
    ocp = _ocp(r, p)
    cwd = os.getcwd(); os.chdir(os.path.join(ICI, "build", r.nom))
    try:
        s = AcadosOcpSolver(ocp, build=generer, generate=generer, verbose=False, check_reuse_possible=not generer)
    finally:
        os.chdir(cwd)
    return s, ocp


# ----------------------------------------------------------------------------------------------- observateur
def gain_kalman(T=TS, sig_m=None, q=(0.0, 0.05, 1.0)):
    """Gain stationnaire pour (angle, vitesse, accélération parasite) mesuré sur l'angle seul."""
    sig_m = sig_m or (2 * np.pi / 2400) / np.sqrt(12)
    A = np.array([[1, T, T * T / 2], [0, 1, T], [0, 0, 1]]); C = np.array([[1.0, 0, 0]])
    Q = np.diag(np.square(q)) + 1e-12 * np.eye(3); R = np.array([[sig_m ** 2]])
    Pp = solve_discrete_are(A.T, C.T, Q, R)
    return (Pp @ C.T / (C @ Pp @ C.T + R)).ravel()


class Nmpc:
    """Loi « NMPC » pour simuler_boucle : loi(t, mesure, u_prec) -> (φ_cmd, gaz)."""

    def __init__(self, r: Reglage, solveur=None, p=None, consigne=None, d_estime=True, q_obs=(0.0, 0.05, 0.1),
                 g_init=0.0, tt_init=None, apercu=False):
        self.r, self.p = r, (p or P.Params())
        self.s = solveur or construire(r, self.p, generer=False)[0]
        self.N = r.n_fin + r.n_gros
        self.ts = np.r_[np.full(r.n_fin, TS), np.full(r.n_gros, r.dt_gros)]
        self.tn = np.r_[0, np.cumsum(self.ts)]
        # prédicteur / observateur : modèle EXACT (clips du servo) — le modèle lissé, sans saturation, croit la tête
        # capable de suivre un saut de consigne et invente un couple de réaction énorme (poussées logicielles)
        self.F = M.integrateur(self.p, TS, 20, exact=True)
        self.consigne = consigne or (lambda t: 0.0)
        self.La = gain_kalman(q=q_obs); self.Lp = gain_kalman(q=(0.0, 0.5, 0.0))[:2]
        self.d_estime = d_estime; self.apercu = apercu
        self.nr = 2 + r.retard                             # pas entre décision et effet
        ph0 = np.pi / 2 if r.gaz_seul else 0.0
        self.hist = [(ph0, g_init)] * (self.nr + 1)        # commandes envoyées (plus récente en dernier)
        self.tt0 = self.p.t_ss(g_init, 11.7) if tt_init is None else tt_init
        self.xh = None; self.d = 0.0
        self.journal = []; self.t_bascule = None; self.t_calc = []; self.t_solve = []; self.statuts = []
        # gaz d'équilibre à l'angle δ (commande.equilibre : tête ≤ 50°) → référence de gaz qui suit la consigne
        import commande as C
        dd = np.arange(-46, 47, 2.0); gg = []
        for x in dd:
            e = C.equilibre(self.p, np.radians(x)); gg.append(e[1] if e else 0.80)
        self.tab_g = (np.radians(dd), np.array(gg))
        self.xs = self.us = None; self.k = 0; self.loin = True
        self.immobile = 0; self.t_force = -1.0

    def _F(self, x, u, d):
        return np.array(self.F(x, u, [d, 1.0, 11.7])).ravel()

    def _gref(self, dref):
        if self.r.gaz_seul or self.r.g_max < 0.8 or dref == 0.0:
            return self.r.g_ref
        return max(self.r.g_ref, float(np.interp(dref, *self.tab_g)))

    def forcer(self, u, g):
        """Commande imposée de l'extérieur (poussée logicielle) : la mémoriser comme envoyée."""
        self.hist[-1] = (u, g)

    def _observer(self, m):
        am, pm = m[0], m[2]
        if self.xh is None:     # initialisation : vitesses mesurées, poussée supposée établie
            self.xh = np.array([am, m[1], pm, m[3], self.tt0]); return
        x = self._F(self.xh, self.hist[-1 - self.nr], self.d)   # commande effective du dernier intervalle
        ea, ep = am - x[0], pm - x[2]
        x[0] += self.La[0] * ea; x[1] += self.La[1] * ea
        if self.d_estime:
            self.d = float(np.clip(self.d + self.La[2] * ea, -5.0, 5.0))
        x[2] += self.Lp[0] * ep; x[3] += self.Lp[1] * ep
        self.xh = x

    def _predire(self):
        """État au moment où la nouvelle commande prendra effet (k + 2 + n), avec les commandes déjà envoyées."""
        x = self.xh.copy()
        for j in range(self.nr):
            x = self._F(x, self.hist[-self.nr + j], self.d)
        return x

    def _chaud(self, x0):
        """Initialisation : trajectoire précédente décalée de 10 ms, sinon état constant."""
        s = self.s
        if self.xs is None:
            if not self.r.gaz_seul and abs(wrap(x0[0] - np.pi)) < np.radians(40):
                # près du sommet : initialiser par un déroulé du LQR du banc (bassin « rattraper ») plutôt que par un
                # état constant (le RTI resterait dans le bassin « laisser tomber et refaire un tour »)
                K = np.array([-5.82, -1.11, 0.057]); x = x0[:5].copy(); u = x0[2]; g = x0[5]
                X, U = [x0], []
                for i in range(self.N):
                    n = int(round(self.ts[i] / TS))
                    u = float(np.clip(-(K @ np.array([wrap(x[0] - np.pi), x[1], u])), -np.radians(self.r.phi_max), np.radians(self.r.phi_max)))
                    for _ in range(n): x = self._F(x, (u, g), self.d)
                    U.append(np.array([u, 0.0])); X.append(np.r_[x, g])
                for i in range(self.N + 1): s.set(i, "x", X[i])
                for i in range(self.N): s.set(i, "u", U[i])
                return
            for i in range(self.N + 1): s.set(i, "x", x0)
            for i in range(self.N): s.set(i, "u", np.array([x0[2], 0.0]))
            return
        t = self.tn + TS
        X = np.stack([np.interp(t, self.tn, self.xs[:, j]) for j in range(6)], 1)
        U = np.stack([np.interp(t[:-1], self.tn[:-1], self.us[:, j]) for j in range(2)], 1)
        X[0] = x0
        for i in range(self.N + 1): s.set(i, "x", X[i])
        for i in range(self.N): s.set(i, "u", U[i])

    def __call__(self, t, m, u_prec):
        t0 = time.perf_counter()
        self._observer(m)
        phic, g = self.decider(t)
        self.hist = self.hist[1:] + [(phic, g)]
        dref = np.radians(self.consigne(t))
        d = (m[0] - np.pi - dref + np.pi) % (2 * np.pi) - np.pi
        if self.t_bascule is None and abs(d) < np.radians(10) and abs(m[1]) < 2.0:
            self.t_bascule = t
        self.t_calc.append(time.perf_counter() - t0); self.k += 1
        return phic, g

    def decider(self, t):
        """Prédiction sur le retard, coup de démarrage / anti-blocage, puis résolution. Renvoie (φ_cmd, gaz) sans
        toucher à l'historique ; le plan complet reste dans self.xs, self.us."""
        x5 = self._predire()
        # coup de démarrage : au repos en bas, tout coût lisse est stationnaire (symétrie) → le solveur ne bouge pas.
        # Tant que E < E_dem, impulsions de pompage comme la loi à la main (signe de α̇), puis le NMPC prend la main.
        E = (0.5 * x5[1] ** 2 + self.p.w02 * (1 - np.cos(x5[0]))) / (2 * self.p.w02)
        # anti-blocage : loin du sommet, le bras peut rester posé sur l'équilibre statique de la bande basse (tête
        # inclinée, plein gaz) — minimum local du problème sur 1 s. Immobile 0,3 s → 1 s de pompage forcé.
        far = abs(wrap(x5[0] - np.pi)) > np.radians(self.r.bascule[1])
        self.immobile = self.immobile + 1 if (far and abs(x5[1]) < 0.5 and E < 0.8) else 0
        if self.immobile >= 30:
            self.t_force = t + 1.0; self.immobile = 0; self.journal.append((t, "anti-blocage"))
        if E < self.r.E_dem or t < self.t_force:
            if self.r.gaz_seul:
                phic, g = np.pi / 2, (self.r.g_ref if x5[1] < 0.05 else 0.0)
            else:
                ph = np.radians(min(self.r.phi_max, 60.0))
                phic, g = (-ph * np.sign(x5[1]) if abs(x5[1]) > 0.05 else ph), (self.r.g_dem or self.r.g_ref)
            g = float(np.clip(g, self.hist[-1][1] - 0.15, self.hist[-1][1] + 0.05))   # rampes du firmware
            self.statuts.append(-1); self.xs = None
            return float(phic), g
        dref = np.radians(self.consigne(t))
        # α ramené dans le tour le plus proche du sommet visé (le coût est périodique, l'état ne l'est pas)
        x5[0] = np.pi + dref + (x5[0] - np.pi - dref + np.pi) % (2 * np.pi) - np.pi
        x0 = np.r_[x5, self.hist[-1][1]]                    # gaz commandé en dernier
        if self.xs is not None and abs(x0[0] - self.xs[1, 0]) > np.pi:   # changement de tour : plan abandonné
            self.xs = None
        s = self.s
        # deux jeux de poids (même solveur) : loin du sommet, coût d'énergie seul (E_ref > 1 pour franchir le sommet
        # malgré un modèle faux) ; près du sommet, coût complet. Hystérésis 40°/60°.
        ec = abs(x0[0] - np.pi - dref)
        if self.loin and ec < np.radians(self.r.bascule[0]): self.loin = False; self.journal.append((t, "près"))
        elif not self.loin and ec > np.radians(self.r.bascule[1]): self.loin = True; self.journal.append((t, "loin"))
        r = self.r
        if self.loin:
            par = np.array([self.d, 1.0, 11.7, dref, r.w_E_loin, r.E_ref, r.g_ref, r.w_a_loin, r.w_v_loin])
        else:
            par = np.array([self.d, 1.0, 11.7, dref, r.w_E, 1.0, r.g_ref, r.w_a, r.w_v])
        if not self.d_estime: par[0] = 0.0
        if self.apercu:      # consigne connue d'avance (séquence programmée) : δ_ref(t + retard + t_i) sur l'horizon
            t_eff = t + self.nr * TS
            for i in range(self.N + 1):
                par[3] = np.radians(self.consigne(t_eff + self.tn[i])); par[6] = self._gref(par[3]); s.set(i, "p", par.copy())
        else:
            par[6] = self._gref(dref)
            for i in range(self.N + 1): s.set(i, "p", par)
        froid = self.xs is None
        self._chaud(x0)
        s.set(0, "lbx", x0); s.set(0, "ubx", x0)
        ts = time.perf_counter(); st = s.solve()
        if froid and self.r.max_iter == 1:      # départ à froid : quelques itérations RTI de plus (= SQP)
            for _ in range(self.r.n_froid):
                if st not in (0, 2): break
                st = s.solve()
        self.t_solve.append(time.perf_counter() - ts)
        self.statuts.append(st)
        X = np.array([s.get(i, "x") for i in range(self.N + 1)]); U = np.array([s.get(i, "u") for i in range(self.N)])
        if st in (0, 2) and np.all(np.isfinite(U)) and np.all(np.isfinite(X)):
            self.xs, self.us = X, U
            phic, g = float(U[0, 0]), float(X[0, 5] + TS * U[0, 1])
        else:                       # échec du QP : on garde la commande précédente et on repart à froid
            self.xs = None; phic, g = self.hist[-1]
        if self.r.gaz_seul: phic = float(np.pi / 2)
        phic = float(np.clip(phic, -np.radians(self.r.phi_max), np.radians(self.r.phi_max))) if not self.r.gaz_seul else phic
        g = float(np.clip(g, 0.0, self.r.g_max))
        return phic, g


if __name__ == "__main__":
    # essai rapide : tenue au sommet puis montée depuis le bas, modèle nominal
    import commande as C
    r = Reglage()
    s, _ = construire(r)
    p = P.Params()
    for nom, x0 in (("sommet+8°", (np.pi + np.radians(8), 0, 0, 0, p.t_ss(0.55, 11.7))), ("bas", (0, 0, 0, 0, 0))):
        loi = Nmpc(r, s, g_init=0.55 if x0[4] else 0.0)
        o = C.simuler_boucle(p, None, 0.55 if x0[4] else 0.0, x0, T=10.0, loi=loi)
        d = np.degrees((o[:, 1] - np.pi + np.pi) % (2 * np.pi) - np.pi)
        print(f"{nom}: |δ| fin {abs(d[-4000:]).max():.2f}°, bascule {loi.t_bascule}, gaz moy {o[:, 6].mean():.2f}, "
              f"calcul médian {1e3*np.median(loi.t_calc):.2f} ms (max {1e3*max(loi.t_calc):.1f}), statuts {np.bincount(loi.statuts)}")
