"""Batteries d'évaluation de l'étage, découpées facteur par facteur (volet étage), et distribution d'entraînement élargie.

Figé AVANT toute évaluation (protocole dans docs/etage.md §1).

Principe (comme les batteries U-* du démonstrateur) : chaque batterie U-x part des conditions VUES et ne change
qu'UN facteur, pris dans la plage « non vu » du volet apprentissage (`modele.tirer(non_vu=True)`). Toutes les batteries sont
tirées avec la MÊME clé : un épisode d'indice i a le même tirage de base dans toutes les batteries (appariement entre
batteries : la différence vu → U-x isole l'effet du facteur x).

| batterie  | ce qui change par rapport à « vu »                                                                 |
|-----------|----------------------------------------------------------------------------------------------------|
| vu        | rien (= modele.tirer(non_vu=False))                                                                |
| U-cardan  | vitesse max du cardan 10 °/s (au lieu de 15 ± 10 %) ET constante de temps + 50 ms (0,10 s)          |
| U-vent    | vent moyen 10-15 m/s (signe aléatoire) + rafale 1 − cos de 5 m/s (au lieu de 0-8 m/s, sans rafale)  |
| U-etats   | départ : 1 500-1 900 ou 2 100-2 500 m, −130 à −110 m/s, 300-400 m, 30-45 m/s, 25-35°, ω 7,5-12 °/s, |
|           | masse 3 800 ou 4 200 kg                                                                             |
| U-poussee | poussée réelle −5 % (k_T = 0,95 au lieu de 0,98-1,02)                                               |
| U-modele  | bras ±8 %, inertie ±25 %, aérodynamique × 0,7-1,3 (au lieu de ±3 %, ±10 %, × 0,85-1,15)             |
| U-tout    | tout à la fois (= modele.tirer(non_vu=True), l'ancien « non vu » du volet apprentissage, nouveaux tirages) |

Graine de test : GRAINE_TEST_H (même graine pour le tirage et le bruit de mesure de toutes les batteries).
Graines de réglage / entraînement / validation : voir les constantes ci-dessous ; aucune ne coïncide avec la graine
de test, et aucune expérience de réglage ne tire une batterie U-*.
"""
import jax
import jax.numpy as jnp

from . import modele as Mo

BATTERIES_H = ('vu', 'U-cardan', 'U-vent', 'U-etats', 'U-poussee', 'U-modele', 'U-tout')
GRAINE_TEST_H = 20261303          # = graine « vu » du volet apprentissage (le vu de E est donc rejoué à l'identique)
GRAINE_VAL_VU = 7777              # validation vu (comme E)
GRAINE_VAL_E = 7878               # validation de la distribution élargie E
GRAINE_REGLAGE = 8500             # réglage CMA-ES (+ génération), distribution vu ou E
GRAINE_DAGGER = 9000              # collecte DAgger (+ itération), distribution E


def tirer_batterie(key, p, batterie):
    """Un scénario (s0, q, vent, rafale) de la batterie `batterie` (voir le tableau du module)."""
    s_v, q_v, vent_v, raf_v = Mo.tirer(key, p, non_vu=False)
    s_n, q_n, vent_n, raf_n = Mo.tirer(key, p, non_vu=True)
    if batterie == 'vu':
        return s_v, q_v, vent_v, raf_v
    if batterie == 'U-tout':
        return s_n, q_n, vent_n, raf_n
    s0, q, vent, raf = s_v, dict(q_v), vent_v, raf_v
    if batterie == 'U-cardan':
        q['k_vit'] = jnp.float32(10.0 / 15.0)
        q['tau_delta'] = p['tau_delta'] + 0.05
    elif batterie == 'U-vent':
        vent, raf = vent_n, raf_n
    elif batterie == 'U-etats':
        s0 = s_n
    elif batterie == 'U-poussee':
        q['k_T'] = jnp.float32(0.95)
    elif batterie == 'U-modele':
        q['k_l'], q['k_J'], q['k_aero'] = q_n['k_l'], q_n['k_J'], q_n['k_aero']
    else:
        raise ValueError(batterie)
    return s0, q, vent, raf


def tirer_scenarios_h(key, n, batterie, p):
    return jax.vmap(lambda k: tirer_batterie(k, p, batterie))(jax.random.split(key, n))


def _u(k, lo, hi):
    return jax.random.uniform(k, (), minval=lo, maxval=hi)


def tirer_elargi(key, p):
    """Distribution d'ENTRAÎNEMENT élargie « E » (DAgger, réglage CMA-ES variante E). Plus large que « vu » sur chaque
    facteur, mais CHAQUE batterie U-x reste en dehors de E sur au moins un axe (extrapolation, pas interpolation) :
    départ 1 600-2 400 m, −120 à −85 m/s, 200-360 m, 20-42 m/s, 12-30°, ω 2-10 °/s, masse 3 850-4 150 kg ;
    poussée × 0,965-1,02 ; cardan 11,5-16,5 °/s et τ + 0-30 ms ; vent 0-12 m/s et rafale 0-3 m/s ;
    bras ±5 %, inertie ±15 %, aéro × 0,8-1,2."""
    ks = jax.random.split(key, 20)
    q = dict(p)
    sgn = jnp.where(jax.random.uniform(ks[14]) < 0.5, -1.0, 1.0)
    z0 = _u(ks[0], 1600.0, 2400.0)
    vz0 = _u(ks[1], -120.0, -85.0)
    x0 = _u(ks[2], 200.0, 360.0)
    vx0 = -_u(ks[3], 20.0, 42.0)
    th0 = jnp.radians(_u(ks[4], 12.0, 30.0))
    om0 = -jnp.radians(_u(ks[5], 2.0, 10.0))
    m0 = _u(ks[6], 3850.0, 4150.0)
    q['k_T'] = _u(ks[7], 0.965, 1.02)
    q['k_vit'] = _u(ks[12], 11.5 / 15.0, 16.5 / 15.0)
    q['tau_delta'] = p['tau_delta'] + _u(ks[16], 0.0, 0.03)
    vm = _u(ks[8], 0.0, 12.0)
    raf = _u(ks[17], 0.0, 3.0)
    q['k_l'] = _u(ks[9], 0.95, 1.05)
    q['k_J'] = _u(ks[10], 0.85, 1.15)
    q['k_aero'] = _u(ks[11], 0.8, 1.2)
    x0, vx0, th0, om0 = sgn * x0, sgn * vx0, sgn * th0, sgn * om0
    s0 = jnp.array([x0, z0, vx0, vz0, th0, om0, 0.0, p['T_min'], m0])
    vent = vm * jnp.where(jax.random.uniform(ks[13]) < 0.5, -1.0, 1.0)
    k2 = jax.random.split(ks[15], 3)
    rafale = jnp.array([_u(k2[0], 2.0, 20.0), _u(k2[1], 1.0, 3.0), raf * jnp.where(jax.random.uniform(k2[2]) < 0.5, -1.0, 1.0)])
    return s0, q, vent, rafale


def tirer_scenarios_e(key, n, p):
    return jax.vmap(lambda k: tirer_elargi(k, p))(jax.random.split(key, n))


def tirer(key, n, distribution, p):
    """distribution : 'vu' / 'E' (réglage, entraînement, validation) ou une batterie U-* (test seulement)."""
    if distribution == 'E':
        return tirer_scenarios_e(key, n, p)
    return tirer_scenarios_h(key, n, distribution, p)
