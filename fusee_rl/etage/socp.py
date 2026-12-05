"""Guidage convexe 3 DDL de l'étage, ramené au plan (volet étage) : convexification sans perte d'Açıkmeşe & Ploen 2007
(même formulation que experiences/c2_verif_convexe.py, qui reproduit A&P 2007 et le cas benchmark de Lee & Lee 2023).

Module SANS JAX (numpy + cvxpy/Clarabel) : il tourne dans des sous-processus (multiprocessing, « spawn »).

Variables : r = [x, z], v, w = ln m, u = T/m (accélération de poussée), σ ≥ ‖u‖ (relaxation sans perte).
Dynamique : trapèzes (comme experiences/c2_verif_convexe.py), accélération extérieure a_ext(t_k) = gravité + traînée évaluée le long du plan
précédent + perturbation estimée (connue au moment de la résolution : paramètre).
Contraintes : ρ1 e^{−w_ref}(1 − δw + δw²/2) ≤ σ ≤ ρ2 e^{−w_ref}(1 − δw) (A&P 2007 éq. 34-36), δw ≥ 0, w_N ≥ ln m_sec,
inclinaison de la poussée ≤ φ_max (u_z ≥ cos φ_max σ), z ≥ 0, vitesse de variation de u_x bornée (le corps et le
cardan sont lents), y compris depuis la poussée horizontale actuelle.
Objectif : maximiser la masse finale, terminal mou (L1) fortement pondéré (r_N = 0, v_N = (0, −0,5 m/s)) pour rester
toujours faisable sous perturbation. Durée de vol libre : recherche unidimensionnelle de t_f (meilleur objectif).
Paramètres cvxpy (DPP) : le problème est compilé une fois par processus, puis seulement re-paramétré.
"""
import math

import numpy as np

_PROB = {}
G0_ISP = 9.807


def _construire(N):
    import cvxpy as cp
    r = cp.Variable((N + 1, 2))
    v = cp.Variable((N + 1, 2))
    w = cp.Variable(N + 1)
    dw = cp.Variable(N + 1)
    u = cp.Variable((N + 1, 2))
    sg = cp.Variable(N + 1)
    P = dict(r0=cp.Parameter(2), v0=cp.Parameter(2), w0=cp.Parameter(), dt=cp.Parameter(nonneg=True),
             dt2=cp.Parameter(nonneg=True), adt=cp.Parameter(nonneg=True), dva=cp.Parameter((N, 2)),
             dra=cp.Parameter((N, 2)), wref=cp.Parameter(N + 1), mu1=cp.Parameter(N + 1, nonneg=True),
             mu2=cp.Parameter(N + 1, nonneg=True), ux0=cp.Parameter(), dumax=cp.Parameter(nonneg=True),
             wsec=cp.Parameter(), cphi=cp.Parameter(nonneg=True), vf=cp.Parameter(2))
    c = [r[0] == P['r0'], v[0] == P['v0'], w[0] == P['w0'], dw == w - P['wref'], dw >= 0, w[N] >= P['wsec']]
    c += [v[1:] == v[:-1] + P['dt'] / 2 * (u[:-1] + u[1:]) + P['dva'],
          r[1:] == r[:-1] + P['dt'] / 2 * (v[:-1] + v[1:]) - P['dt2'] * (u[1:] - u[:-1]) + P['dra'],
          w[1:] == w[:-1] - P['adt'] * (sg[:-1] + sg[1:])]
    c += [cp.norm(u, 2, axis=1) <= sg,
          sg >= cp.multiply(P['mu1'], 1 - dw + cp.square(dw) / 2),
          sg <= cp.multiply(P['mu2'], 1 - dw),
          u[:, 1] >= P['cphi'] * sg,
          r[:N, 1] >= 0,
          cp.abs(u[1:, 0] - u[:-1, 0]) <= P['dumax'],
          cp.abs(u[0, 0] - P['ux0']) <= P['dumax']]
    obj = cp.Maximize(w[N] - 0.01 * cp.norm(r[N], 1) - 0.01 * cp.norm(v[N] - P['vf'], 1)
                      - 1e-4 * cp.sum(cp.abs(u[1:, 0] - u[:-1, 0])))
    prob = cp.Problem(obj, c)
    return prob, P, dict(r=r, v=v, w=w, u=u, sg=sg)


def _probleme(N):
    if N not in _PROB:
        _PROB[N] = _construire(N)
    return _PROB[N]


def trainee(v, phi, m, cfg):
    """Accélération de traînée (N+1, 2) le long d'un profil de vitesse (air au repos ; le vent passe par la
    perturbation estimée), axe du corps ≈ direction de poussée φ (comme le modèle du guidage de l'expert)."""
    b = np.stack([np.sin(phi), np.cos(phi)], -1)
    va = np.sum(v * b, -1, keepdims=True)
    vl = v - va * b
    F = -0.5 * cfg['rho'] * (cfg['CdA_ax'] * np.abs(va) * va * b + cfg['CdA_lat'] * np.linalg.norm(vl, axis=-1, keepdims=True) * vl)
    return F / m[:, None]


def resoudre(pb, cfg, tf, plan_prec=None):
    """pb : dict(r0, v0, m0, dacc (2), ux0) ; plan_prec : dict(t, v, m, u) (profil pour la traînée), ou None.
    Renvoie dict(objectif, tf, u (N+1, 2), sg, r, v, m) ou None (échec du solveur)."""
    import cvxpy as cp
    N = cfg['N']
    prob, P, X = _probleme(N)
    dt = tf / N
    t = np.arange(N + 1) * dt
    alpha = 1.0 / (cfg['isp'] * G0_ISP)
    rho1, rho2 = cfg['rho1'], cfg['rho2']
    m0 = pb['m0']
    mref = np.maximum(m0 - alpha * rho2 * t, cfg['m_sec'])
    wref = np.log(mref)
    if plan_prec is None:
        f = (t / tf)[:, None]
        vp = (1 - f) * pb['v0'][None] + f * np.asarray(cfg['vf'])[None]
        mp = m0 - alpha * 0.5 * (rho1 + rho2) * t
        php = np.zeros(N + 1)
    else:
        tp = plan_prec['t']
        vp = np.stack([np.interp(t, tp, plan_prec['v'][:, i]) for i in range(2)], -1)
        mp = np.interp(t, tp, plan_prec['m'])
        up = np.stack([np.interp(t, tp, plan_prec['u'][:, i]) for i in range(2)], -1)
        php = np.arctan2(up[:, 0], np.maximum(up[:, 1], 1e-3))
    a_ext = trainee(vp, php, mp, cfg) + np.array([0.0, -cfg['g']]) + np.asarray(pb['dacc'])[None]
    P['r0'].value = np.asarray(pb['r0'], float)
    P['v0'].value = np.asarray(pb['v0'], float)
    P['w0'].value = math.log(m0)
    P['dt'].value = dt
    P['dt2'].value = dt * dt / 12
    P['adt'].value = alpha * dt / 2
    P['dva'].value = dt / 2 * (a_ext[:-1] + a_ext[1:])
    P['dra'].value = -dt * dt / 12 * (a_ext[1:] - a_ext[:-1])
    P['wref'].value = wref
    P['mu1'].value = rho1 / mref
    P['mu2'].value = rho2 / mref
    P['ux0'].value = float(pb['ux0'])
    P['dumax'].value = cfg['du_max'] * dt
    P['wsec'].value = math.log(cfg['m_sec'])
    P['cphi'].value = math.cos(cfg['phi_max'])
    P['vf'].value = np.asarray(cfg['vf'], float)
    try:
        prob.solve(solver=cp.CLARABEL, warm_start=True)
    except Exception:
        return None
    if prob.status not in ('optimal', 'optimal_inaccurate') or X['u'].value is None:
        return None
    return dict(objectif=float(prob.value), tf=float(tf), t=t, u=X['u'].value.copy(), sg=X['sg'].value.copy(),
                r=X['r'].value.copy(), v=X['v'].value.copy(), m=np.exp(X['w'].value))


def chercher_tf(pb, cfg, tfs, plan_prec=None):
    best = None
    for tf in tfs:
        s = resoudre(pb, cfg, float(tf), plan_prec)
        if s is not None and (best is None or s['objectif'] > best['objectif']):
            best = s
    return best


def resoudre_episode(arg):
    """Une résolution pour un épisode (appelée dans un sous-processus). arg = (pb, cfg, mode, tf_c, plan_prec)."""
    pb, cfg, mode, tf_c, plan_prec = arg
    if mode == 'init':
        tfs = tf_c * np.array([0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5])
        best = chercher_tf(pb, cfg, tfs, None)
        if best is None:
            return None
        # deuxième passe : traînée le long du premier plan, recherche fine autour du meilleur t_f
        best2 = chercher_tf(pb, cfg, best['tf'] * np.array([0.94, 1.0, 1.06]), best)
        return best2 or best
    tfs = np.maximum(tf_c * np.array(cfg['facteurs']), cfg['tf_min'])
    return chercher_tf(pb, cfg, tfs, plan_prec)


def resoudre_lot(args):
    return [resoudre_episode(a) for a in args]
