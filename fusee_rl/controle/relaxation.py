"""Certificat d'IMPOSSIBILITÉ physique d'un atterrissage réussi (relaxation convexe, point matériel).

Si même la relaxation ci-dessous est infaisable, AUCUN contrôleur ne peut réussir l'épisode (seuils de succès de D) :
on ne garde que des contraintes NÉCESSAIRES, toutes plus permissives que la physique du simulateur :
- point matériel (attitude, cardan et moteurs supposés instantanés à l'intérieur des bornes ci-dessous) ;
- poussée ‖a_k‖ ≤ T_haut(t)/m : poussée statique maximale au régime plein gaz (point fixe tension en charge /
  régime à l'état de charge initial, + 1 % de marge),
  multipliée par le gain maximal de l'effet d'avance en descente (max sur la vitesse axiale) et par le bruit de poussée
  RÉALISÉ de l'épisode (rejoué depuis la clé de l'épisode : il ne dépend pas des commandes), intensité d'anneau = 1 ;
- force aérodynamique quelconque de norme ≤ D_max (borne échantillonnée sur le modèle aéro du simulateur, × 1,5), de
  composante verticale ascendante ≤ table verticale (vitesse de descente initiale + 1,2 m/s, v_h,lim) + traînée des
  hélices bornée par c_ram √(T m g) (|v_z| + v_h,lim) (descente supposée ne pas accélérer) ;
- direction de poussée dans un cône autour de l'axe initial du corps, de demi-angle
  θ(t) = butée combinée du cardan (26,9°) + |ω_xy,0| t + α_max t² / 2 (α_max : moment maximal du cardan à T_haut et
  moment aéro maximal, sur l'inertie minimale, × 1,2) ; aucune contrainte une fois θ(t) ≥ 90° ;
- contact au temps libre t_f ≤ 30 s, à une hauteur du CdG compatible avec une inclinaison ≤ 5°, avec
  ‖p_xy‖ ≤ 0,5 m, |v_z| ≤ 1 m/s, ‖v_xy‖ ≤ 0,3 m/s (seuils de D) ; pas de contact avant (CdG au-dessus du plus bas
  possible pour une inclinaison ≤ 60°, sinon l'épisode est une perte de contrôle).
On minimise un relâchement s des seuils terminaux ; l'épisode est déclaré IMPOSSIBLE si s > 5 % pour tous les t_f
d'une grille géométrique de 0,05 à 30 s (discrétisation bloquée d'ordre 0, N = 60 nœuds, revérifiée à N = 200).
Hypothèses non garanties (dites dans le rapport) : borne aéro échantillonnée, vitesse air bornée par
|v0| + vent + 3σ + rafale + 4 m/s, discrétisation.
"""
import math

import cvxpy as cp
import jax
import jax.numpy as jnp
import numpy as np

from .. import dynamique as dy
from .. import env as E
from . import commun as C
from . import evaluation as Ev

N_NOEUDS = 60


# ======================================================================= bornes physiques par épisode
def bruit_poussee_realise(sc, cfg, n_ctrl):
    """Séquence bT (pas physiques) réalisée dans l'épisode : même chaîne de clés que env.step (indépendante des
    commandes). Renvoie le max de bT sur chaque pas de commande (n_ctrl,)."""
    e, _ = E.reset(sc['key'], cfg, None, None, p_fixe=sc['p'])
    aT = cfg.dt_phys / sc['p']['vrs_bruit_tau']

    def pas(c, _):
        key, bT = c
        key, kw, km = jax.random.split(key, 3)
        b = jax.random.normal(kw, (cfg.n_sous, 4))

        def sp(bT, bw):
            bT = bT * (1 - aT) + jnp.sqrt(2 * aT) * bw[3]
            return bT, bT
        bT, s = jax.lax.scan(sp, bT, b)
        return (key, bT), jnp.max(s)
    _, m = jax.lax.scan(pas, (e.key, jnp.zeros(())), None, length=n_ctrl)
    return m


def poussee_haute_statique(p, soc, vin_max=20.0, bT_niveaux=None):
    """Poussée maximale avec effet d'avance ET bruit d'anneau tourbillonnaire, pour chaque niveau de bruit bT :
    max sur (régime ≤ plein gaz à l'OCV, vitesse axiale v_in ∈ [−vin_max, 0]) de Σ kT w² f_in (1 + vrs·intens·max(bT,0)).
    Renvoie (table (len(bT_niveaux),), régimes max)."""
    kT, kQ = C.coefs_rotors(p)
    # régime plein gaz au point fixe (tension EN CHARGE à l'état de charge initial : la charge ne fait que baisser)
    V = dy.ocv(p, soc)
    for _ in range(8):
        wmax, _ = dy.moteur_regime_etabli(p, jnp.ones(2), V, kQ)
        V, _ = dy.tension_batterie(p, soc, wmax, kQ)
    wmax = wmax * 1.01
    ws = jnp.linspace(0.3, 1.0, 15)[:, None] * wmax[None, :]
    vin = jnp.linspace(-1.0, 0.0, 61) * vin_max
    bTs = jnp.linspace(0.0, 6.0, 25) if bT_niveaux is None else bT_niveaux

    def T(w, v, bT):
        T0 = kT * w * w
        dl, intens = dy.facteur_vrs(p, v, jnp.sum(T0))
        f = jnp.clip(1.0 - dl / (p['kp_avance'] * jnp.maximum(w, 50.0)), 0.0, 1.5)
        return jnp.sum(T0 * f) * (1.0 + p['vrs_bruit'] * intens * bT)
    Ts = jax.vmap(lambda bT: jnp.max(jax.vmap(lambda w: jax.vmap(lambda v: T(w, v, bT))(vin))(ws)))(bTs)
    return Ts, wmax, bTs


def bornes_aero(p, vlim, wmax, key, n=4096):
    """Max échantillonné de ‖F_aéro + F_ram‖ (N) et ‖M_aéro + M_ram‖ (N.m) pour |v_air| ≤ vlim, |ω| ≤ 4 rad/s,
    attitude et cardan quelconques, régimes ≤ wmax (modèle aéro de dynamique.derivee)."""
    ks = jax.random.split(key, 6)
    u = jax.random.normal(ks[0], (n, 3))
    v = u / jnp.linalg.norm(u, axis=1, keepdims=True) * vlim * jax.random.uniform(ks[1], (n, 1)) ** (1 / 3)
    q = jax.random.normal(ks[2], (n, 4))
    q = q / jnp.linalg.norm(q, axis=1, keepdims=True)
    om = jax.random.normal(ks[3], (n, 3)) * 1.5
    om = om * jnp.minimum(1.0, 4.0 / jnp.linalg.norm(om, axis=1, keepdims=True))
    w = jax.random.uniform(ks[4], (n, 2)) * wmax
    d = jax.random.uniform(ks[5], (n, 2), minval=-1, maxval=1) * p['cardan_butee']

    def f(vi, qi, oi, wi, di):
        x = dy.etat_initial((0.0, 0.0, 50.0), vi, qi, oi, wi, 0.8, di)
        _, info = dy.derivee(x, jnp.concatenate([di, jnp.ones(2)]), jnp.zeros(3), p, aux=True)
        F = info['F_aero_b'] + info['F_ram_b']
        r_ram = jnp.array([0.0, 0.0, p['z_ram']]) - p['cdg']
        Mm = info['M_aero_b'] + jnp.cross(r_ram, info['F_ram_b'])
        return jnp.linalg.norm(F), jnp.linalg.norm(Mm)
    Fs, Ms = jax.vmap(f)(v, q, om, w, d)
    return jnp.max(Fs), jnp.max(Ms)


def coef_aero_quadratique(p, key, n=4096):
    """max échantillonné de ‖F_aéro fuselage‖ / |v_air|² (N s²/m²), inclinaison ≤ 60°, |ω| ≤ 4 rad/s (le terme
    |ω|·r est couvert par une marge de vitesse de 4 rad/s × 0,6 m dans l'appelant), régimes nuls (pas de traînée des
    hélices : bornée à part, linéaire en v)."""
    ks = jax.random.split(key, 4)
    u = jax.random.normal(ks[0], (n, 3))
    v = u / jnp.linalg.norm(u, axis=1, keepdims=True) * jax.random.uniform(ks[1], (n, 1), minval=1.0, maxval=20.0)
    th = jnp.radians(60.0) * jnp.sqrt(jax.random.uniform(ks[2], (n,)))
    ph = jax.random.uniform(ks[3], (n,)) * 2 * jnp.pi

    def f(vi, t, f_):
        q = dy.quat_axe_angle(jnp.array([jnp.cos(f_), jnp.sin(f_), 0.0]), t)
        x = dy.etat_initial((0.0, 0.0, 50.0), vi, q, (0.0, 0.0, 0.0), (0.0, 0.0), 0.8)
        _, info = dy.derivee(x, jnp.zeros(4), jnp.zeros(3), p, aux=True)
        return jnp.linalg.norm(info['F_aero_b']) / jnp.sum(vi ** 2)
    return jnp.max(jax.vmap(f)(v, th, ph))


VZ_T, VH_T = np.linspace(0.0, 14.0, 15), np.linspace(0.0, 20.0, 11)


def table_aero_verticale(p, key, n_att=192):
    """Force aéro VERTICALE ascendante maximale du fuselage (N) pour une descente à |v_z| (air venant du bas) avec un
    vent relatif horizontal v_h : max sur les attitudes d'inclinaison ≤ 60° (azimut quelconque), × 1,2.
    Table (len(VZ_T), len(VH_T)). La traînée des hélices est traitée à part (formule exacte)."""
    k1, k2 = jax.random.split(key)
    th = jnp.radians(60.0) * jnp.sqrt(jax.random.uniform(k1, (n_att,)))
    ph = jax.random.uniform(k2, (n_att,)) * 2 * jnp.pi
    th = th.at[0].set(0.0)

    def fz(vz, vh, t, f_):
        q = dy.quat_axe_angle(jnp.array([jnp.cos(f_), jnp.sin(f_), 0.0]), t)
        x = dy.etat_initial((0.0, 0.0, 50.0), (vh, 0.0, -vz), q, (0.0, 0.0, 0.0), (0.0, 0.0), 0.8)
        _, info = dy.derivee(x, jnp.zeros(4), jnp.zeros(3), p, aux=True)
        return (dy.quat_rot(q) @ info['F_aero_b'])[2]
    tab = jax.vmap(lambda vz: jax.vmap(lambda vh: jnp.max(jax.vmap(lambda t, f_: fz(vz, vh, t, f_))(th, ph)))(jnp.asarray(VH_T)))(jnp.asarray(VZ_T))
    return 1.2 * jnp.maximum(tab, 0.0)


def hauteurs_contact(p):
    """(hauteur min du CdG au premier contact pour une inclinaison ≤ 60°, hauteurs min et max pour ≤ 5°)."""
    rc = dy.points_contact(p) - p['cdg']

    def h(theta, phi):
        ax = jnp.array([jnp.cos(phi), jnp.sin(phi), 0.0])
        R = dy.quat_rot(dy.quat_axe_angle(ax, theta))
        return jnp.max(-(rc @ R.T)[:, 2])
    th60 = jnp.linspace(0.0, jnp.radians(60.0), 31)
    th5 = jnp.linspace(0.0, jnp.radians(5.0), 6)
    ph = jnp.linspace(0.0, 2 * jnp.pi, 37)
    H60 = jax.vmap(lambda t: jax.vmap(lambda f: h(t, f))(ph))(th60)
    H5 = jax.vmap(lambda t: jax.vmap(lambda f: h(t, f))(ph))(th5)
    return jnp.min(H60), jnp.min(H5), jnp.max(H5)


def preparer(scen, p_nom, plages, graine=0):
    """Bornes physiques de chaque épisode (numpy) : dict de tableaux (n,)."""
    cfg = Ev.cfg_eval()
    n_ctrl = int(round(Ev.T_MAX / cfg.dt))
    n = len(np.asarray(scen['soc']))

    def un(sc, k):
        p = sc['p']
        vmoy = jnp.linalg.norm(sc['vent_moyen'])
        vlim = jnp.linalg.norm(sc['vel']) + vmoy + 3 * p['vent_sigma'] + jnp.linalg.norm(sc['rafale'][2:5]) + 4.0
        Ttab, wmax, bTs = poussee_haute_statique(p, sc['soc'], vin_max=vlim)
        VINS = jnp.linspace(0.0, 30.0, 31)
        Tgrille = jax.vmap(lambda vm: poussee_haute_statique(p, sc['soc'], vin_max=jnp.maximum(vm, 1e-3))[0])(VINS)
        Fm, Mm = bornes_aero(p, vlim, wmax, k)
        I = p['inertie_cdg']
        Imin = jnp.min(jnp.linalg.eigvalsh(I[0:2, 0:2]))
        bT = bruit_poussee_realise(sc, cfg, n_ctrl)
        Tup = jnp.interp(jnp.clip(bT, 0.0, 6.0), bTs, Ttab)
        l = p['cdg'][2]
        alpha = 1.2 * (jnp.max(Tup) * jnp.sin(p['cardan_butee']) * l + 1.5 * Mm) / Imin
        h60, h5lo, h5hi = hauteurs_contact(p)
        cq = 1.3 * coef_aero_quadratique(p, jax.random.fold_in(k, 7))
        Fz_tab = table_aero_verticale(p, jax.random.fold_in(k, 11))
        vh_lim = jnp.linalg.norm(sc['vel'][0:2]) + vmoy + 3 * p['vent_sigma'] + jnp.linalg.norm(sc['rafale'][2:5]) + 2.4
        R = dy.quat_rot(sc['q'])
        return dict(Fz_tab=Fz_tab, Tgrille=Tgrille, bT=jnp.clip(bT, 0.0, 6.0), cq=cq, vh_lim=vh_lim, c_ram=p['c_ram'] * jnp.sqrt(jnp.max(Tup) * p['masse'] * p['gravite']),
                    incl0=dy.inclinaison(sc['q']), Tup=Tup, Dmax=1.5 * Fm, alpha=alpha, m=p['masse'], g=p['gravite'], e0=R[:, 2],
                    om0=jnp.linalg.norm(sc['om'][0:2]), p0=sc['pos'], v0=sc['vel'], h60=h60, h5lo=h5lo, h5hi=h5hi,
                    butee=jnp.arccos(jnp.cos(p['cardan_butee']) ** 2) + jnp.radians(0.3))
    ks = jax.random.split(jax.random.PRNGKey(graine), n)
    out = jax.jit(jax.vmap(un))(scen, ks)
    return jax.tree_util.tree_map(np.asarray, out)


# ======================================================================= SOCP paramétré
class Probleme:
    def __init__(self, N=N_NOEUDS):
        self.N = N
        self.p0 = cp.Parameter(3)
        self.v0 = cp.Parameter(3)
        self.dt = cp.Parameter(nonneg=True)
        self.dt2 = cp.Parameter(nonneg=True)
        self.Aup = cp.Parameter(N, nonneg=True)
        self.Dmax = cp.Parameter(nonneg=True)
        self.Dz = cp.Parameter(nonneg=True)          # force aéro verticale ascendante max / m
        self.cosk = cp.Parameter(N, nonneg=True)
        self.Mk = cp.Parameter(N, nonneg=True)
        self.e0 = cp.Parameter(3)
        self.gdt = cp.Parameter(3)       # g dt
        self.gdt2 = cp.Parameter(3)      # g dt^2 / 2
        self.h60 = cp.Parameter()
        self.h5lo = cp.Parameter()
        self.h5hi = cp.Parameter()
        p = cp.Variable((N + 1, 3))
        v = cp.Variable((N + 1, 3))
        a = cp.Variable((N, 3))
        d = cp.Variable((N, 3))
        s = cp.Variable(nonneg=True)
        S = Ev.SEUILS
        cons = [p[0] == self.p0, v[0] == self.v0,
                v[1:] == v[:-1] + self.dt * (a + d) + np.ones((N, 1)) @ cp.reshape(self.gdt, (1, 3), order='C'),
                p[1:] == p[:-1] + self.dt * v[:-1] + self.dt2 * (a + d) + np.ones((N, 1)) @ cp.reshape(self.gdt2, (1, 3), order='C'),
                cp.norm(a, 2, axis=1) <= self.Aup,
                cp.norm(d, 2, axis=1) <= self.Dmax,
                d[:, 2] <= self.Dz,
                a @ self.e0 + self.Mk >= cp.multiply(self.cosk, cp.norm(a, 2, axis=1)),
                p[1:N, 2] >= self.h60,
                p[N, 2] >= self.h5lo, p[N, 2] <= self.h5hi,
                cp.norm(p[N, 0:2]) <= S['xy'] * (1 + s),
                cp.abs(v[N, 2]) <= S['vz'] * (1 + s),
                cp.norm(v[N, 0:2]) <= S['vxy'] * (1 + s)]
        self.s = s
        self.pb = cp.Problem(cp.Minimize(s), cons)

    def resoudre(self, b, i, tf, dt_ctrl=0.01):
        N = self.N
        dt = tf / N
        self.p0.value = b['p0'][i].astype(float)
        self.v0.value = b['v0'][i].astype(float)
        self.dt.value, self.dt2.value = dt, 0.5 * dt * dt
        g = np.array([0.0, 0.0, -float(b['g'][i])])
        self.gdt.value, self.gdt2.value = g * dt, g * 0.5 * dt * dt
        # poussée max sur chaque intervalle (max du bruit réalisé sur l'intervalle)
        Tup = b['Tup'][i]
        k0 = np.floor(np.arange(N) * dt / dt_ctrl).astype(int)
        k1 = np.minimum(np.ceil((np.arange(N) + 1) * dt / dt_ctrl).astype(int), len(Tup))
        Tk = np.array([Tup[min(a_, len(Tup) - 1):max(b_, a_ + 1)].max() for a_, b_ in zip(k0, k1)])
        A = Tk / float(b['m'][i])
        self.Aup.value = A
        self.Dmax.value = float(b['Dmax'][i]) / float(b['m'][i])
        vzm = min(abs(float(b['v0'][i][2])) + 1.2, 14.0)
        col = np.array([np.interp(vzm, VZ_T, b['Fz_tab'][i][:, j]) for j in range(len(VH_T))])
        Fr = float(b['c_ram'][i]) * (vzm + float(b['vh_lim'][i]))
        self.Dz.value = min(float(b['Dmax'][i]), np.interp(min(float(b['vh_lim'][i]), 20.0), VH_T, col) + Fr) / float(b['m'][i])
        t1 = (np.arange(N) + 1) * dt
        th = float(b['butee'][i]) + float(b['om0'][i]) * t1 + 0.5 * float(b['alpha'][i]) * t1 ** 2
        libre = th >= np.pi / 2 - 1e-3
        self.cosk.value = np.where(libre, 0.0, np.cos(np.minimum(th, np.pi / 2)))
        self.Mk.value = np.where(libre, A * 1.01 + 1e-3, 0.0)
        self.e0.value = b['e0'][i].astype(float)
        self.h60.value = float(b['h60'][i])
        self.h5lo.value, self.h5hi.value = float(b['h5lo'][i]), float(b['h5hi'][i])
        try:
            self.pb.solve(solver=cp.CLARABEL)
        except Exception:
            return np.inf
        if self.pb.status in ('optimal', 'optimal_inaccurate'):
            return float(self.s.value)
        return np.inf


GRILLE_TF = np.geomspace(0.05, Ev.T_MAX, 48)


def relachement_min(b, i, pb=None, grille=GRILLE_TF, arret=0.0):
    """min sur t_f du relâchement s (0 : faisable pour la relaxation). Arrêt anticipé dès s <= arret."""
    pb = pb or Probleme()
    best = np.inf
    for tf in grille:
        s = pb.resoudre(b, i, tf)
        best = min(best, s)
        if best <= arret:
            break
    return best


# ======================================================================= certificat vertical (plus serré)
def certificat_vertical(b, i, dt=0.001, t_max=Ev.T_MAX):
    """Vitesse verticale minimale |v_z| atteignable au premier contact, en freinant au MAXIMUM physiquement possible :
    poussée verticale ≤ max sur θ ≥ θ_min(t) de T_haut(v_in(θ), bT(t)) cos θ, avec θ_min(t) = max(0, θ0 − butée −
    |ω_xy,0| t − α_max t²/2) (l'attitude ne se redresse pas plus vite) et v_in(θ) = |v_z| cos θ + v_h sin θ (vitesse
    axiale, qui fixe l'effet d'avance et le bruit d'anneau tourbillonnaire) ; + composante verticale exacte de la traînée
    des hélices c_ram √(T m g) (|v_z| sin²θ + v_h sin θ cos θ) ; + force aéro verticale du fuselage ≤ table (max sur les
    attitudes ≤ 60°, × 1,2) à (|v_z| + 1,2, v_h,lim), v_h,lim = vitesse horizontale initiale + vent + 3σ + rafale + 2,4 ; contact au plus tôt à la hauteur h60 du CdG (le plus bas possible pour une inclinaison
    ≤ 60°). Le freinage maximal à chaque instant arrive à chaque hauteur au plus tard et au plus lentement (comparaison
    monotone). Renvoie |v_z| au contact (0 si la descente peut être arrêtée au-dessus du sol)."""
    z, v = float(b['p0'][i][2]), float(b['v0'][i][2])
    if v >= -Ev.SEUILS['vz']:
        return 0.0
    m, g = float(b['m'][i]), float(b['g'][i])
    Tup = b['Tup'][i]
    th0, but, om0, al = float(b['incl0'][i]), float(b['butee'][i]), float(b['om0'][i]), float(b['alpha'][i])
    cq, cr, vh = float(b['cq'][i]), float(b['c_ram'][i]), float(b['vh_lim'][i])
    h = float(b['h60'][i])
    Tg, bTseq, Fz = b['Tgrille'][i], b['bT'][i], b['Fz_tab'][i]          # (31 vitesses axiales max, 25 niveaux de bT)
    VINS, BTS = np.linspace(0.0, 30.0, 31), np.linspace(0.0, 6.0, 25)
    t = 0.0
    while t < t_max:
        k = min(int(t / 0.01), len(bTseq) - 1)
        phi = max(0.0, th0 - but - om0 * t - 0.5 * al * t * t)
        ths = np.linspace(min(phi, math.pi / 2), math.pi / 2, 12)
        vin = np.minimum(abs(v) * np.cos(ths) + vh * np.sin(ths), 30.0)
        jb = bTseq[k] / 0.25
        j0 = min(int(jb), 23); fb = jb - j0
        Tb = Tg[:, j0] * (1 - fb) + Tg[:, j0 + 1] * fb            # T(vin_max) au niveau de bruit courant
        vzm = min(abs(v) + 1.2, 14.0)
        # traînée des hélices : composante verticale de -c (v - (v.a) a) pour une poussée inclinée de theta
        Fr = cr * (abs(v) * np.sin(ths) ** 2 + vh * np.sin(ths) * np.cos(ths))
        Tv = np.interp(vin, VINS, Tb) * np.cos(ths) + Fr
        iz = np.interp(vzm, VZ_T, np.arange(len(VZ_T)))
        i0 = min(int(iz), len(VZ_T) - 2); fz_ = iz - i0
        col = Fz[i0] * (1 - fz_) + Fz[i0 + 1] * fz_
        Fa = np.interp(min(vh, 20.0), VH_T, col)
        a = (Tv.max() + Fa) / m - g
        v += a * dt
        z += v * dt
        t += dt
        if v >= 0.0:
            return 0.0
        if z <= h:
            return abs(v)
    return 0.0
