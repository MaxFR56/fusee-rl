"""Évaluation vectorisée (env_jax de rl_banc2, gaz 0) d'un contrôleur tête seule partant de l'équilibre.
Fonctions réutilisables : simuler(M, cfg, n, T, ...) → dict (temps de tenue, etc.)."""
import functools, numpy as np, jax, jax.numpy as jnp
import tete as T
E = T.E
SEUIL_CHUTE = np.radians(10.0)


def etat_equilibre(key, n, cfg, p_mod=None, d_init=0.0, v_init=0.0):
    s = E.reset(key, n, cfg)
    p = dict(s.p)
    if p_mod:
        for k, f in p_mod.items():
            p[k] = f(p[k]) if callable(f) else jnp.full_like(p[k], f)
    k1, k2 = jax.random.split(jax.random.fold_in(key, 3))
    deq = -p["c_par"] / p["w02"]
    d0 = deq + d_init * jax.random.normal(k1, (n,))
    v0 = v_init * jax.random.normal(k2, (n,))
    z = jnp.zeros(n)
    x = (jnp.pi + d0, v0, z, z, z)
    am = jnp.round((x[0] + p["biais_a"]) / E.QA) * E.QA
    s = s._replace(x=x, p=p, gz=z, hgaz=jnp.zeros((n, 4)), hphi=jnp.zeros((n, 4)), u_prec=jnp.zeros((n, 2)), am=am,
                   va=z, va_obs=z, pm=z, Vb=jnp.full((n,), 11.99), omp=z)
    return s


def d_vrai(s):
    return s.p["c_par"] - s.p["w02"] * s.p["biais_a"]


@functools.partial(jax.jit, static_argnames=("cfg", "nk", "oracle"))
def _run(s, Mj, cfg, nk, oracle):
    n = s.x[0].shape[0]
    M = Mj
    xh = jnp.zeros((n, T.NX + 1))
    am0 = s.am - jnp.pi
    xh = xh.at[:, 0].set(am0)
    if oracle:
        xh = xh.at[:, T.NX].set(d_vrai(s))
    def pas(c, k):
        s, xh, tchute, umax, sumu2 = c
        y = jnp.stack([E.wrap(s.am - jnp.pi), s.pm], -1)
        u, xh, xe = T.ctrl_pas(xh, y, s.u_prec[:, 0], M)
        s, cmd = E.avancer(s, jnp.stack([u, jnp.zeros(n)], -1), cfg)
        dd = jnp.abs(E.wrap(s.x[0] - jnp.pi))
        tchute = jnp.where((dd > SEUIL_CHUTE) & (tchute < 0), k * E.TS, tchute)
        vivant = tchute < 0
        umax = jnp.maximum(umax, jnp.abs(u) * vivant)
        sumu2 = sumu2 + u * u * vivant
        return (s, xh, tchute, umax, sumu2), None
    c0 = (s, xh, jnp.full((n,), -1.0), jnp.zeros(n), jnp.zeros(n))
    (s, xh, tchute, umax, sumu2), _ = jax.lax.scan(pas, c0, jnp.arange(1, nk + 1))
    return tchute, umax, sumu2


def simuler(M, cfg, n=1024, T_s=30.0, graine=0, p_mod=None, oracle=True, d_init=0.0, v_init=0.0):
    key = jax.random.PRNGKey(graine)
    s = etat_equilibre(key, n, cfg, p_mod, d_init, v_init)
    Mj = {k: jnp.asarray(v, jnp.float32) for k, v in M.items()}
    nk = int(round(T_s / E.TS))
    tchute, umax, sumu2 = _run(s, Mj, cfg, nk, oracle)
    tchute = np.asarray(tchute); t = np.where(tchute < 0, T_s, tchute)
    return dict(tient=float(np.mean(tchute < 0)), t_med=float(np.median(t)), t_moy=float(np.mean(t)),
                t_p10=float(np.percentile(t, 10)), u_rms_deg=float(np.degrees(np.sqrt(np.mean(np.asarray(sumu2) / (t / E.TS))))),
                t=t)


# ------------------------------------------------------------------------------------------------ contrôleur v2 (z)
def servo_pred(p, phi, w, cmds_sub):
    """Propage le modèle non linéaire du servo (env_jax.acc_servo) sur les sous-pas d'un pas : cmds_sub (20, n)."""
    def corps(c, cs):
        phi, w = c
        ww = E.acc_servo(p, phi, w, cs); w = w + E.H * ww; phi = phi + E.H * w
        return (phi, w), None
    (phi, w), _ = jax.lax.scan(corps, (phi, w), cmds_sub)
    return phi, w


def cmds_sous_pas(hist_app, nds):
    """Commandes vues par le servo à chaque sous-pas du pas courant : hist_app (n, 3) = [u_{k−1}, u_{k−2}, u_{k−3}]."""
    j = jnp.arange(E.NSOUS)
    i = jnp.clip(-((j - nds) // E.NSOUS), 0, 2)
    return hist_app[:, i].T


@functools.partial(jax.jit, static_argnames=("cfg", "nk", "oracle", "kphi"))
def _run_z(s, M, pn, cfg, nk, oracle, kphi):
    n = s.x[0].shape[0]
    z0 = E.wrap(s.am - jnp.pi)
    d0 = d_vrai(s) if oracle else jnp.zeros(n)
    xz = jnp.stack([z0, jnp.zeros(n), d0], -1)
    nds = jnp.round(pn["s_td"] / E.H).astype(jnp.int32) + 1
    def pas(c, k):
        s, xz, hist, ph, wh, tchute, umax, sumu2 = c
        yd = E.wrap(s.am - jnp.pi); yp = s.pm
        ph = ph + kphi * (yp - ph)                              # observateur du servo : modèle non linéaire + recalage
        u, xz, xe = T.ctrl_z_pas(xz, yd, yp, wh, hist, M)
        s, cmd = E.avancer(s, jnp.stack([u, jnp.zeros(n)], -1), cfg)
        # prédiction du servo pour le pas suivant (commandes appliquées pendant ce pas : u_{k−1}, u_{k−2}, …)
        cs = cmds_sous_pas(hist, nds)
        pnb = {kk: jnp.broadcast_to(v, (n,)) for kk, v in pn.items()}
        ph, wh = servo_pred(pnb, ph, wh, cs)
        hist = jnp.concatenate([u[:, None], hist[:, :2]], 1)
        dd = jnp.abs(E.wrap(s.x[0] - jnp.pi))
        tchute = jnp.where((dd > SEUIL_CHUTE) & (tchute < 0), k * E.TS, tchute)
        vivant = tchute < 0
        umax = jnp.maximum(umax, jnp.abs(u) * vivant); sumu2 = sumu2 + u * u * vivant
        return (s, xz, hist, ph, wh, tchute, umax, sumu2), None
    z = jnp.zeros(n)
    c0 = (s, xz, jnp.zeros((n, 3)), z, z, jnp.full((n,), -1.0), z, z)
    (s, xz, hist, ph, wh, tchute, umax, sumu2), _ = jax.lax.scan(pas, c0, jnp.arange(1, nk + 1))
    return tchute, umax, sumu2


def simuler_z(M, cfg, n=1024, T_s=30.0, graine=0, p_mod=None, oracle=True, d_init=0.0, v_init=0.0, kphi=0.5):
    key = jax.random.PRNGKey(graine)
    s = etat_equilibre(key, n, cfg, p_mod, d_init, v_init)
    Mj = {k: (jnp.asarray(v, jnp.float32) if isinstance(v, np.ndarray) else float(v)) for k, v in M.items()}
    pn = {k: jnp.float32(v) for k, v in T.params_nom().items()}       # le contrôleur ne connaît que le nominal
    nk = int(round(T_s / E.TS))
    tchute, umax, sumu2 = _run_z(s, Mj, pn, cfg, nk, oracle, kphi)
    tchute = np.asarray(tchute); t = np.where(tchute < 0, T_s, tchute)
    return dict(tient=float(np.mean(tchute < 0)), t_med=float(np.median(t)), t_moy=float(np.mean(t)),
                t_p10=float(np.percentile(t, 10)), u_rms_deg=float(np.degrees(np.sqrt(np.mean(np.asarray(sumu2) / (t / E.TS))))),
                t=t)


@functools.partial(jax.jit, static_argnames=("cfg", "nk", "oracle", "kphi"))
def _run_v3(s, M, pn, cfg, nk, oracle, kphi):
    n = s.x[0].shape[0]
    z0 = E.wrap(s.am - jnp.pi)
    d0 = d_vrai(s) if oracle else jnp.zeros(n)
    xz = jnp.stack([z0, jnp.zeros(n), d0], -1)
    pnb = {kk: jnp.broadcast_to(v, (n,)) for kk, v in pn.items()}
    nds = jnp.round(pn["s_td"] / E.H).astype(jnp.int32) + 1
    L = M["L"]
    def pas(c, k):
        s, xz, hist, ph, wh, tchute, umax, sumu2 = c
        yd = E.wrap(s.am - jnp.pi); yp = s.pm
        ph = ph + kphi * (yp - ph)
        zm = yd + pn["kap"] * yp + pn["eta"] * jnp.sin(yp)
        xe = xz + (zm - xz[:, 0])[:, None] * L[None, :]
        u = T.loi_z(xe, ph, wh, hist, M)
        s, cmd = E.avancer(s, jnp.stack([u, jnp.zeros(n)], -1), cfg)
        cs = cmds_sous_pas(hist, nds)
        xz, ph, wh = T.predire_jax(xe, ph, wh, cs, pnb)
        hist = jnp.concatenate([u[:, None], hist[:, :2]], 1)
        dd = jnp.abs(E.wrap(s.x[0] - jnp.pi))
        tchute = jnp.where((dd > SEUIL_CHUTE) & (tchute < 0), k * E.TS, tchute)
        vivant = tchute < 0
        umax = jnp.maximum(umax, jnp.abs(u) * vivant); sumu2 = sumu2 + u * u * vivant
        return (s, xz, hist, ph, wh, tchute, umax, sumu2), None
    z = jnp.zeros(n)
    c0 = (s, xz, jnp.zeros((n, 3)), z, z, jnp.full((n,), -1.0), z, z)
    (s, xz, hist, ph, wh, tchute, umax, sumu2), _ = jax.lax.scan(pas, c0, jnp.arange(1, nk + 1))
    return tchute, umax, sumu2


def simuler_v3(M, cfg, n=1024, T_s=30.0, graine=0, p_mod=None, oracle=True, d_init=0.0, v_init=0.0, kphi=0.5, p_ctrl=None):
    """p_ctrl : modifications des paramètres CONNUS du contrôleur (par défaut nominal)."""
    key = jax.random.PRNGKey(graine)
    s = etat_equilibre(key, n, cfg, p_mod, d_init, v_init)
    Mj = {k: (jnp.asarray(v, jnp.float32) if isinstance(v, np.ndarray) else float(v)) for k, v in M.items()}
    pn = T.params_nom()
    if p_ctrl: pn.update(p_ctrl)
    pn = {k: jnp.float32(v) for k, v in pn.items()}
    nk = int(round(T_s / E.TS))
    tchute, umax, sumu2 = _run_v3(s, Mj, pn, cfg, nk, oracle, kphi)
    tchute = np.asarray(tchute); t = np.where(tchute < 0, T_s, tchute)
    return dict(tient=float(np.mean(tchute < 0)), t_med=float(np.median(t)), t_moy=float(np.mean(t)),
                t_p10=float(np.percentile(t, 10)), u_rms_deg=float(np.degrees(np.sqrt(np.mean(np.asarray(sumu2) / (t / E.TS))))),
                t=t)
