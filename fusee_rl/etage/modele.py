"""Étage réutilisable de classe CALLISTO (premier modèle de l'étage) : modèle PLAN (x horizontal, z vertical, tangage θ),
masse variable, poussée bornée T_min > poids (pas de vol stationnaire : « hoverslam »), cardan lent (±10°, 15 °/s).

Paramètres : `params/etage_callisto.json` (Lee & Lee 2023, Carradori 2024 tab. 2.1, 3.2 ; calculs de docs/litterature.md §1bis pour le bras et
l'inertie ; hypothèses marquées). État s (9) = [x, z, vx, vz, θ, ω, δ, T, m] ; commande u (2) = [δ_c (rad), T_c (N)].
Conventions : θ = inclinaison de l'axe (nez vers +x si θ > 0) ; poussée dans le monde T [sin(θ+δ), cos(θ+δ)] ;
moment au CdG : J ω' = −l(m) T sin δ (la tuyère pousse le bas de l'étage vers +x, le nez part vers −x) ;
traînée axiale et latérale au CdG (pas de moment aérodynamique dans cette version).
Simplifications assumées (docs/apprentissage.md §6) : plan au lieu de 6 DDL, pas d'ailerons ni de RCS, Terre plate.
"""
import json
import os

import jax
import jax.numpy as jnp
import numpy as np

RAC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FICHIER = os.path.join(RAC, 'params', 'etage_callisto.json')
NS, NU = 9, 2


def charger():
    d = json.load(open(FICHIER))
    return {k: jnp.float32(v['valeur']) for k, v in d['parametres'].items()}


def bras_inertie(p, m):
    """Bras pivot -> CdG et inertie latérale, interpolés linéairement en masse entre plein (m_ref0) et arrivée (m_ref1)."""
    f = jnp.clip((p['m_ref0'] - m) / (p['m_ref0'] - p['m_ref1']), -0.5, 2.0)
    return p['l0'] + f * (p['l1'] - p['l0']), p['J0'] + f * (p['J1'] - p['J0'])


def derivee(s, u, p, vent=0.0, dacc=jnp.zeros(3)):
    """p : paramètres (éventuellement tirés : facteurs k_T, k_vit, k_l, k_J, k_aero inclus avec valeur 1 au nominal)."""
    x, z, vx, vz, th, om, d, T, m = s
    kT, kv = p.get('k_T', 1.0), p.get('k_vit', 1.0)
    dmax, vmax = p['delta_max'], p['delta_vit'] * kv
    dp = jnp.clip((jnp.clip(u[0], -dmax, dmax) - d) / p['tau_delta'], -vmax, vmax)
    Tp = (jnp.clip(u[1], p['T_min'], p['T_max']) - T) / p['tau_T']
    Te = kT * T
    l, J = bras_inertie(p, m)
    l, J = l * p.get('k_l', 1.0), J * p.get('k_J', 1.0)
    ka = p.get('k_aero', 1.0)
    b = jnp.array([jnp.sin(th), jnp.cos(th)])
    vr = jnp.array([vx - vent, vz])
    va = jnp.dot(vr, b)
    vl = vr - va * b
    Fd = -0.5 * p['rho'] * ka * (p['CdA_ax'] * jnp.abs(va) * va * b + p['CdA_lat'] * jnp.linalg.norm(vl) * vl)
    F = Te * jnp.array([jnp.sin(th + d), jnp.cos(th + d)]) + Fd
    acc = F / m + jnp.array([0.0, -p['g']]) + dacc[0:2]
    omp = -l * Te * jnp.sin(d) / J + dacc[2]
    mp = -Te / (p['isp'] * p['g0'])
    return jnp.array([vx, vz, acc[0], acc[1], om, omp, dp, Tp, mp])


def pas_rk4(s, u, p, dt, vent=0.0, dacc=jnp.zeros(3)):
    f = lambda s_: derivee(s_, u, p, vent, dacc)
    k1 = f(s)
    k2 = f(s + 0.5 * dt * k1)
    k3 = f(s + 0.5 * dt * k2)
    k4 = f(s + dt * k3)
    return s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


# ======================================================================= tâche
SEUILS = dict(x=10.0, vz=2.0, vx=1.5, theta_deg=3.0, om_degs=3.0)   # Carradori GR-04 à GR-09


def succes_toucher(s):
    x, z, vx, vz, th, om = s[0], s[1], s[2], s[3], s[4], s[5]
    return ((jnp.abs(x) <= SEUILS['x']) & (jnp.abs(vz) <= SEUILS['vz']) & (jnp.abs(vx) <= SEUILS['vx'])
            & (jnp.abs(th) <= jnp.radians(SEUILS['theta_deg'])) & (jnp.abs(om) <= jnp.radians(SEUILS['om_degs'])))


def _u(k, lo, hi):
    return jax.random.uniform(k, (), minval=lo, maxval=hi)


def _deux_plages(k, a, b, c, d):
    k1, k2 = jax.random.split(k)
    return jnp.where(jax.random.uniform(k1) < 0.5, _u(k2, a, b), _u(k2, c, d))


def tirer(key, p, non_vu=False):
    """Scénario (distributions de docs/apprentissage.md §6, ramenées au plan : la composante horizontale est la norme des deux axes).
    Renvoie (état initial, paramètres tirés, vent moyen, rafale (t0, durée, amplitude))."""
    ks = jax.random.split(key, 16)
    q = dict(p)
    sgn = jnp.where(jax.random.uniform(ks[14]) < 0.5, -1.0, 1.0)
    if non_vu:
        z0 = _deux_plages(ks[0], 1500.0, 1900.0, 2100.0, 2500.0)
        vz0 = _u(ks[1], -130.0, -110.0)
        x0 = _u(ks[2], 300.0, 400.0)
        vx0 = -_u(ks[3], 30.0, 45.0)
        th0 = jnp.radians(_u(ks[4], 25.0, 35.0))
        om0 = -jnp.radians(_u(ks[5], 7.5, 12.0))
        m0 = jnp.where(jax.random.uniform(ks[6]) < 0.5, 3800.0, 4200.0)
        q['k_T'] = jnp.float32(0.95)
        q['k_vit'] = jnp.where(jax.random.uniform(ks[7]) < 0.5, 10.0 / 15.0, 1.0)
        q['tau_delta'] = p['tau_delta'] + 0.05
        vm = _u(ks[8], 10.0, 15.0)
        raf = 5.0
        q['k_l'] = 1.0 + 0.08 * jnp.where(jax.random.uniform(ks[9]) < 0.5, -1.0, 1.0)
        q['k_J'] = 1.0 + 0.25 * jnp.where(jax.random.uniform(ks[10]) < 0.5, -1.0, 1.0)
        q['k_aero'] = _u(ks[11], 0.7, 1.3)
    else:
        z0 = _u(ks[0], 1900.0, 2100.0)
        vz0 = _u(ks[1], -110.0, -90.0)
        x0 = _u(ks[2], 180.0, 220.0) * jnp.sqrt(2.0)
        vx0 = -_u(ks[3], 20.0, 30.0) * jnp.sqrt(2.0)
        th0 = jnp.radians(_u(ks[4], 15.0, 25.0))
        om0 = -jnp.radians(_u(ks[5], 2.5, 7.5))
        m0 = _u(ks[6], 3900.0, 4100.0)
        q['k_T'] = _u(ks[7], 0.98, 1.02)
        q['k_vit'] = _u(ks[12], 0.9, 1.1)
        vm = _u(ks[8], 0.0, 8.0)
        raf = 0.0
        q['k_l'] = _u(ks[9], 0.97, 1.03)
        q['k_J'] = _u(ks[10], 0.9, 1.1)
        q['k_aero'] = _u(ks[11], 0.85, 1.15)
    # symétrie : départ à gauche ou à droite de la cible ; vitesse horizontale vers la cible ; inclinaison « de freinage »
    x0, vx0, th0, om0 = sgn * x0, sgn * vx0, sgn * th0, sgn * om0
    T0 = p['T_min']
    s0 = jnp.array([x0, z0, vx0, vz0, th0, om0, 0.0, T0, m0])
    vent = vm * jnp.where(jax.random.uniform(ks[13]) < 0.5, -1.0, 1.0)
    k2 = jax.random.split(ks[15], 3)
    rafale = jnp.array([_u(k2[0], 2.0, 20.0), _u(k2[1], 1.0, 3.0), raf * jnp.where(jax.random.uniform(k2[2]) < 0.5, -1.0, 1.0)])
    return s0, q, vent, rafale


def vent_t(vent, rafale, t):
    s = jnp.clip((t - rafale[0]) / rafale[1], 0.0, 1.0)
    return vent + 0.5 * (1 - jnp.cos(2 * jnp.pi * s)) * rafale[2]


def pas_plan(s, u, p, h, dacc=jnp.zeros(3)):
    """Pas du modèle de PLANIFICATION (pas longs) : actionneurs intégrés exactement (1er ordre + limite de vitesse du
    cardan), puis corps rigide par RK4 avec les actionneurs tenus à leur valeur moyenne sur le pas (stable pour h >> τ)."""
    d, T = s[6], s[7]
    dmax, vmax = p['delta_max'], p['delta_vit']
    dc = jnp.clip(u[0], -dmax, dmax)
    Tc = jnp.clip(u[1], p['T_min'], p['T_max'])
    a_d = 1.0 - jnp.exp(-h / p['tau_delta'])
    d2 = d + jnp.clip((dc - d) * a_d, -vmax * h, vmax * h)
    T2 = Tc + (T - Tc) * jnp.exp(-h / p['tau_T'])
    sm = s.at[6].set(0.5 * (d + d2)).at[7].set(0.5 * (T + T2))

    def f(sr):
        full = jnp.concatenate([sr[0:6], sm[6:8], sr[6:7]])
        return derivee(full, jnp.array([sm[6], sm[7]]), p, 0.0, dacc)[jnp.array([0, 1, 2, 3, 4, 5, 8])]
    sr = jnp.concatenate([s[0:6], s[8:9]])
    k1 = f(sr)
    k2 = f(sr + 0.5 * h * k1)
    k3 = f(sr + 0.5 * h * k2)
    k4 = f(sr + h * k3)
    sr = sr + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return jnp.concatenate([sr[0:6], jnp.array([d2, T2]), sr[6:7]])
