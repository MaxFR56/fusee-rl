#!/usr/bin/env python3
"""Reproduction d'un chiffre de performance d'un contrôleur publié sur SON banc d'essai :
Gaudet, Linares & Furfaro 2020, « Deep reinforcement learning for six degree-of-freedom planetary landing »,
Adv. Space Res. 65(7) (arXiv:1810.08719), tableau 7 : guidage DR/DV (ZEM/ZEV, D'Souza 1997) en 3 DDL,
**carburant 279 ± 14 kg (min 251, max 335) sur 10 000 épisodes**.

Banc (tableau 3 de l'article ; poussée et critère de succès de l'article compagnon arXiv:1904.09865, tableau 2, éq. 9) :
- Mars : g = 3,7114 m/s², Isp = 225 s, g_ref = 9,8 m/s² ; RK4 à 0,05 s ; guidage toutes les 0,2 s ;
- x ∈ [0, 2000] m, y ∈ [−1000, 1000] m, z ∈ [2300, 2400] m ; vx ∈ [−70, −10], vy ∈ [−30, 30], vz ∈ [−90, −70] m/s ;
- m0 = 2000 kg × U(0,95 ; 1,05) ; force parasite : moyenne U(±100 N) par épisode et par axe + bruit gaussien σ = 100 N ;
- ‖T‖ ∈ [2 000 ; 15 000] N (hypothèse : article compagnon) ; sensibilité à 20 000 N (4 × 5 000 N, article principal) ;
- loi : a = 6 (r_f − r − v t_go) / t_go² − 2 (v_f − v) / t_go − g ; t_go = plus grande racine positive de
  (½ gᵀg) t⁴ − 2 (vᵀv + v_fᵀv + v_fᵀv_f) t² + 12 t (r_f − r)ᵀ(v + v_f) − 18 ‖r_f − r‖² = 0 (Hawkins 2013, éq. 2.110) ;
- point de passage à 15 m (« ajoute ≈ 20 kg ») : phase 1 vers (0, 0, 15) m à v_f = (0, 0, −2) m/s, puis phase 2 vers
  (0, 0, 0) à v_f = (0, 0, −1) m/s (vitesses : hypothèse, calquées sur la récompense de l'article) ;
- succès (compagnon, éq. 9) : au sol ‖r‖ < 5 m, ‖v‖ < 2 m/s.
Choix non spécifiés dans l'article : signalés « hypothèse » ci-dessus ; leur effet est mesuré (variantes).
Sortie : experiences/resultats_f/gaudet_drdv.json
"""
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = jnp.array([0.0, 0.0, -3.7114])
ISP, GREF = 225.0, 9.8
DT, DT_G = 0.05, 0.2
N_PAS = int(200 / DT)


def t_go(r, v, rf, vf, kg=1.0, Gam=0.0):
    gg = kg * kg * jnp.dot(G, G)
    dr = rf - r
    c = jnp.array([Gam + 0.5 * gg, 0.0, -2 * (jnp.dot(v, v) + jnp.dot(vf, v) + jnp.dot(vf, vf)), 12 * jnp.dot(dr, v + vf),
                   -18 * jnp.dot(dr, dr)])
    rac = jnp.roots(c, strip_zeros=False)
    ok = (jnp.abs(rac.imag) < 1e-6 * (1 + jnp.abs(rac.real))) & (rac.real > 0)
    return jnp.max(jnp.where(ok, rac.real, 0.0))


def episode(k, Tmax, Tmin=2000.0, passage=True, h_p=15.0, vp=-2.0, vsol=-1.0, kg=1.0, Gam=0.0, decompte=False):
    ks = jax.random.split(k, 8)
    U = lambda kk, lo, hi, sh=(): jax.random.uniform(kk, sh, minval=lo, maxval=hi)
    r0 = jnp.array([U(ks[0], 0.0, 2000.0), U(ks[1], -1000.0, 1000.0), U(ks[2], 2300.0, 2400.0)])
    v0 = jnp.array([U(ks[3], -70.0, -10.0), U(ks[4], -30.0, 30.0), U(ks[5], -90.0, -70.0)])
    m0 = 2000.0 * U(ks[6], 0.95, 1.05)
    kf, kb = jax.random.split(ks[7])
    F_moy = U(kf, -100.0, 100.0, (3,))
    n_g = int(round(DT_G / DT))
    bruits = 100.0 * jax.random.normal(kb, (N_PAS // n_g + 1, 3))

    def f(s, T, Fe):
        r, v, m = s[0:3], s[3:6], s[6]
        return jnp.concatenate([v, T / m + G + Fe / m, jnp.array([-jnp.linalg.norm(T) / (ISP * GREF)])])

    def pas(c, i):
        s, T, phase, fini, s_sol, tg_d = c
        r, v, m = s[0:3], s[3:6], s[6]
        # guidage toutes les 0,2 s
        nouv = passage & (phase == 0) & (r[2] <= h_p + 0.5)
        phase = jnp.where(nouv, 1, phase)
        rf = jnp.where((phase == 0) & passage, jnp.array([0.0, 0.0, h_p]), jnp.zeros(3))
        vf = jnp.where((phase == 0) & passage, jnp.array([0.0, 0.0, vp]), jnp.array([0.0, 0.0, vsol]))
        tg_calc = jnp.maximum(t_go(r, v, rf, vf, kg, Gam), 1e-2)
        # variante « décompte » : t_go calculé au début de chaque phase puis décompté (forme Apollo)
        tg_d = jnp.where((i == 0) | nouv, tg_calc, jnp.maximum(tg_d - DT, 0.5))
        tg = jnp.where(decompte, tg_d, tg_calc)
        a = 6 * (rf - r - v * tg) / tg ** 2 - 2 * (vf - v) / tg - G
        Tn = m * a
        n = jnp.linalg.norm(Tn) + 1e-9
        Tn = Tn * jnp.clip(n, Tmin, Tmax) / n
        T = jnp.where(i % n_g == 0, Tn, T)
        Fe = F_moy + bruits[i // n_g]
        k1 = f(s, T, Fe); k2 = f(s + 0.5 * DT * k1, T, Fe); k3 = f(s + 0.5 * DT * k2, T, Fe); k4 = f(s + DT * k3, T, Fe)
        s2 = s + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        # toucher : interpolation linéaire au passage de z = 0
        touche = ~fini & (s2[2] <= 0.0)
        lam = s[2] / jnp.maximum(s[2] - s2[2], 1e-9)
        s_int = s + lam * (s2 - s)
        s_sol = jnp.where(touche, s_int, s_sol)
        fini = fini | touche
        s2 = jnp.where(fini, s, s2)
        return (s2, T, phase, fini, s_sol, tg_d), None

    s0 = jnp.concatenate([r0, v0, m0[None]])
    (s, T, ph, fini, s_sol, _), _ = jax.lax.scan(pas, (s0, jnp.zeros(3), jnp.zeros((), jnp.int32), jnp.zeros((), bool), s0, jnp.zeros(())),
                                               jnp.arange(N_PAS))
    carb = m0 - s_sol[6]
    r_err = jnp.linalg.norm(s_sol[0:3])
    v_err = jnp.linalg.norm(s_sol[3:6])
    return dict(carburant=carb, r=r_err, v=v_err, vz=s_sol[5], fini=fini, m0=m0)


def campagne(n, Tmax, graine=1810, **kw):
    with jax.enable_x64(True):                      # double précision limitée à ce calcul (racines de la quartique)
        ks = jax.random.split(jax.random.PRNGKey(graine), n)
        out = jax.jit(jax.vmap(lambda k: episode(k, Tmax, **kw)))(ks)
        o = {k: np.asarray(v) for k, v in out.items()}
    c = o['carburant'][o['fini']]
    succ = o['fini'] & (o['r'] < 5.0) & (o['v'] < 2.0)
    return dict(n=n, Tmax_N=Tmax, carburant_moy=float(c.mean()), carburant_std=float(c.std()), carburant_min=float(c.min()),
                carburant_max=float(c.max()), succes=float(succ.mean()), r_moy=float(o['r'].mean()), r_std=float(o['r'].std()),
                r_max=float(o['r'].max()), v_moy=float(o['v'].mean()), vz_moy=float(o['vz'].mean()), vz_std=float(o['vz'].std()),
                touche=float(o['fini'].mean()), options={k: v for k, v in kw.items()})


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    res = dict(publie=dict(source='Gaudet, Linares & Furfaro 2020, tableau 7 (10 000 épisodes)', carburant_moy=279.0,
                           carburant_std=14.0, carburant_min=251.0, carburant_max=335.0),
               variantes={})
    VAR = [('reference : [2 ; 15] kN, passage 15 m, g_tgo = g', 15000.0, dict(passage=True)),
           ('sans point de passage', 15000.0, dict(passage=False)),
           ('4 moteurs [4 ; 20] kN, passage 15 m', 20000.0, dict(passage=True, Tmin=4000.0)),
           ('passage 15 m, v_f = -1 / -0,5 m/s', 15000.0, dict(passage=True, vp=-1.0, vsol=-0.5)),
           ('g_tgo = 0,5 g', 15000.0, dict(passage=True, kg=0.5)),
           ('g_tgo = 0,7 g', 15000.0, dict(passage=True, kg=0.7)),
           ('g_tgo = 1,5 g', 15000.0, dict(passage=True, kg=1.5)),
           ('g_tgo = 2 g', 15000.0, dict(passage=True, kg=2.0)),
           ('Gamma = 1', 15000.0, dict(passage=True, Gam=1.0)),
           ('Gamma = 5', 15000.0, dict(passage=True, Gam=5.0))]
    for nom, Tmax, kw in VAR:
        t0 = time.time()
        r = campagne(n, Tmax, **kw)
        r['duree_s'] = time.time() - t0
        res['variantes'][nom] = r
        print('%-42s carburant %.1f ± %.1f kg (min %.0f, max %.0f)  succès %.3f  ‖r‖ %.2f ± %.2f m  ‖v‖ %.2f m/s  (%.0f s)' % (
            nom, r['carburant_moy'], r['carburant_std'], r['carburant_min'], r['carburant_max'], r['succes'], r['r_moy'],
            r['r_std'], r['v_moy'], r['duree_s']), flush=True)
    os.makedirs(os.path.join(RAC, 'experiences', 'resultats_f'), exist_ok=True)
    json.dump(res, open(os.path.join(RAC, 'experiences', 'resultats_f', 'gaudet_drdv.json'), 'w'), indent=1, ensure_ascii=False)
