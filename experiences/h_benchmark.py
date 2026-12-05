#!/usr/bin/env python3
"""Volet étage — cas benchmark de Lee & Lee (2023) rejoué en BOUCLE FERMÉE sur le modèle plan de l'étage.

Départ (Lee & Lee ; Carradori 2024 tab. 2.1) : altitude 600 m, déport horizontal (50, −50) m, vitesse (−60 ; −10, 10) m/s,
4 000 kg. Le déport et la vitesse horizontale sont alignés : le cas est PLAN, x0 = 70,7 m, v_x0 = −14,1 m/s (vers la cible).
HYPOTHÈSES : axe vertical au départ (θ0 = 0, ω0 = 0), poussée initiale T_min, paramètres nominaux, sans vent ; bruit de
mesure normal, 200 tirages de bruit (même départ). Publié (6 DDL avec aéro et ailerons ; chiffres rapportés par
Carradori 2024) : 247,40 kg, 12,12 s.
Sortie : experiences/resultats_h/benchmark.json ; docs/figures/h_benchmark.png
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fusee_rl.etage import convexe as Cx

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(RAC, 'experiences', 'resultats_h')


def main():
    Cx.demarrer_pool()
    import jax, jax.numpy as jnp, numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from fusee_rl.etage import modele as Mo, evaluation as Ev, simulation_h as Sh, oracle as Or, socp
    sys.path.insert(0, os.path.join(RAC, 'experiences'))
    import h_evaluation as He
    p = Mo.charger()
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    meths = sys.argv[2].split(',') if len(sys.argv) > 2 else ['expert_v2', 'expert_v3', 'convexe', 'cascade_vu', 'cascade_E',
                                                               'amortie_E']
    s0 = jnp.array([np.hypot(50, 50), 600.0, -np.hypot(10, 10), -60.0, 0.0, 0.0, 0.0, float(p['T_min']), 4000.0], jnp.float32)
    q = dict(p, k_T=jnp.float32(1.0), k_vit=jnp.float32(1.0), k_l=jnp.float32(1.0), k_J=jnp.float32(1.0), k_aero=jnp.float32(1.0))
    sc = (jnp.tile(s0, (n, 1)), {k: jnp.full((n,), v, jnp.float32) for k, v in q.items()}, jnp.zeros(n), jnp.tile(jnp.array([0.0, 1.0, 0.0]), (n, 1)))   # rafale nulle (durée 1 s : évite 0/0)
    # borne convexe en boucle ouverte, mêmes hypothèses que le guidage (avec traînée, marge de poussée 85 %)
    cfg = Cx.GuidageConvexe(p).cfg
    pb = dict(r0=np.array([np.hypot(50, 50), 600.0]), v0=np.array([-np.hypot(10, 10), -60.0]), m0=4000.0, dacc=np.zeros(2), ux0=0.0)
    bo = socp.chercher_tf(pb, dict(cfg, rho=0.0, rho2=100e3, du_max=1e3, phi_max=np.radians(89.0), vf=(0.0, 0.0)), np.arange(10.0, 16.01, 0.25))
    res = dict(note='Modèle plan, toucher à 0,1 m (|v_z| ≈ 0,7-1,2 m/s), départ vertical supposé, 200 tirages de bruit de mesure.',
               boucle_ouverte_convexe_sans_trainee=dict(ergols=float(4000 - bo['m'][-1]), tf=bo['tf']), resultats={})
    res['resultats']['borne convexe 3 DDL (boucle ouverte, sans traînée ni attitude)'] = dict(
        succes='—', ergols='%.1f' % (4000 - bo['m'][-1]), duree='%.2f' % bo['tf'])
    traces = {}
    for nom in meths + ['oracle']:
        if nom == 'oracle':
            fab = lambda ex, q_, v, r: Or.ExpertPrivilegie(q_, v, r, p, h_courbe=300.0)
            m, tr = Sh.simuler_gen(fab, sc, p, bruit=False, graine=1, trace=True, pas_trace=2, t_max=40.0)
            nom_aff = 'expert v2 privilégié (sans bruit)'
        else:
            try:
                ctrl = He.fabrique(nom, p)
            except Exception as ex:
                print('saut', nom, ex); continue
            m, tr = Sh.simuler_gen(lambda ex, q_, v, r, c=ctrl: c, sc, p, graine=1, trace=True, pas_trace=2, t_max=40.0)
            nom_aff = nom
        s = Ev.succes(m)
        e = m['ergols'][m['toucher']]
        t = m['t'][m['toucher']]
        st = m['s_toucher'][m['toucher']]
        cl = {k: round(v, 3) for k, v in Ev.resumer(m)['classes_echec'].items() if v > 0}
        res['resultats'][nom_aff] = dict(succes='%d / %d' % (s.sum(), n),
                                         ergols='%.1f ± %.1f' % (e.mean(), e.std()) if len(e) else '—',
                                         duree='%.2f ± %.2f' % (t.mean(), t.std()) if len(t) else '—',
                                         toucher=('|x| %.2f m, v_z %.2f m/s, |v_x| %.2f m/s, |θ| %.2f°, |ω| %.2f °/s' % (
                                             np.abs(st[:, 0]).mean(), st[:, 3].mean(), np.abs(st[:, 2]).mean(),
                                             np.degrees(np.abs(st[:, 4])).mean(), np.degrees(np.abs(st[:, 5])).mean())) if len(st) else '—',
                                         classes_echec=cl)
        traces[nom_aff] = tr['s'][0]
        print(nom_aff, res['resultats'][nom_aff], flush=True)
    json.dump(res, open(os.path.join(OUT, 'benchmark.json'), 'w'), indent=1, ensure_ascii=False)
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axs = plt.subplots(1, 3, figsize=(10, 3))
    for k, s in traces.items():
        z = s[:, 1]
        fin = int(np.argmax(z <= Ev.H_CONTACT)) + 1 if np.any(z <= Ev.H_CONTACT) else len(z)
        t = np.arange(fin) * Ev.DT * 2
        axs[0].plot(s[:fin, 0], z[:fin], lw=1, label=k)
        axs[1].plot(t, s[:fin, 7] / 1e3, lw=1)
        axs[2].plot(t, np.degrees(s[:fin, 4]), lw=1)
    axs[0].set_xlabel('x (m)'); axs[0].set_ylabel('z (m)')
    axs[1].set_xlabel('t (s)'); axs[1].set_ylabel('poussée (kN)')
    axs[2].set_xlabel('t (s)'); axs[2].set_ylabel('θ (°)')
    axs[0].legend(fontsize=6, frameon=False)
    fig.suptitle('Cas benchmark de Lee & Lee rejoué en boucle fermée (publié : 247,4 kg, 12,12 s)', fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(RAC, 'docs', 'figures', 'h_benchmark.png'), dpi=160)
    Cx.fermer_pool()


if __name__ == '__main__':
    main()
