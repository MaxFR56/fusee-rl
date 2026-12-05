#!/usr/bin/env python3
"""Site — traces 3D complètes (quaternion d'attitude, cardan, gaz) pour les reconstitutions animées du site.

Aucun réglage : les MÊMES contrôleurs (params/ inchangés, politiques du volet apprentissage, réglages de F/H déjà publiés) sont
rejoués sur les MÊMES épisodes de test que experiences/s_grille_traces.py (graine 20261203 + indice de batterie) ; seule
différence, l'attitude complète est enregistrée (les traces de resultats_s n'ont que l'inclinaison). Le succès de chaque
épisode rejoué est comparé à celui des npz de D/E (N = 1 000) : champ « coherent » (le GPU n'est pas déterministe à
1-2 épisodes près).

Parties :
  batteries : 7 batteries × épisodes de resultats_s × 6 méthodes (cascade, LQR, guidage, MPC, amortie 48×48, PPO) ;
  echecs    : cas concrets de « pourquoi pas 100 % » (volet borne a posteriori) : U-etats certifiés impossibles (freinage vertical),
              U-capteurs ratés par le MPC mais réussis avec l'état vrai (estimation), U-vent ratés même avec l'état vrai
              et l'oracle privilégié (rafales futures) ; MPC normal et MPC à état vrai ;
  horizon   : MPC iLQR à N = 10, 20, 30, 40, 60 pas de 40 ms sur les épisodes de V (comme s_grille_traces.py) ;
  grille    : vitesse maximale du cardan × vent moyen × (MPC, amortie 48×48, LQR) × 3 états initiaux de V (système
              simulé modifié, contrôleurs nominaux, comme s_grille_traces.py) ;
  etage     : étage réutilisable (modèle plan, volet étage) : cas publié de Lee & Lee (2023) en boucle fermée et
              3 épisodes des batteries « vu » et « U-tout », 4 méthodes (convexe, cascade CMA-ES, expert iLQR v3,
              politique retenue).

  XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.6 \
  .venv/bin/python experiences/site_traces.py [--parties batteries,echecs,horizon,grille,etage]
Sorties : experiences/resultats_site/{batteries_<bat>, echecs, horizon, grille, etage}.json.gz ;
  experiences/resultats_site/brut/V__mpc_N<N>.npz (horizons absents du volet commande optimale, 1 000 épisodes de V, mêmes graines)
Durée : ≈ 40-60 min sur la RTX 5090 (XLA_PYTHON_CLIENT_MEM_FRACTION=0.6).
"""
import argparse, gzip, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser()
ap.add_argument('--parties', default='batteries,echecs,etage')
ap.add_argument('--batteries', default='N,V,U-etats,U-vent,U-modele,U-capteurs,U-tout')
ap.add_argument('--vitesses_deg_s', default='30,45,90,180,270,364')
ap.add_argument('--vents', default='0,1.25,2.5,3.75,5,6.25,7.5')
ap.add_argument('--n_grille', type=int, default=10, help='départs par case (succès) ; traces gardées pour les 3 premiers')
ap.add_argument('--n_ep', type=int, default=12, help='épisodes rejoués par batterie (ceux de resultats_s, puis les suivants)')
ap.add_argument('--horizons', default='10,15,20,25,30,40,50,60')
args = ap.parse_args()
parties = args.parties.split(',')
RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(RAC, 'experiences', 'resultats_site')
BRUT_SITE = os.path.join(OUT, 'brut')
os.makedirs(BRUT_SITE, exist_ok=True)
if 'etage' in parties:
    from fusee_rl.etage import convexe as Cx
    Cx.demarrer_pool()                       # avant tout calcul JAX (fork)
import jax
import jax.numpy as jnp
import numpy as np


def ecrire(nom, obj):
    f = os.path.join(OUT, nom + '.gz')
    with gzip.open(f, 'wt', encoding='utf-8', compresslevel=9) as fh:
        json.dump(obj, fh, separators=(',', ':'), ensure_ascii=False)
    print('écrit %s (%.0f ko)' % (f, os.path.getsize(f) / 1024), flush=True)


r = lambda v, d=3: np.round(np.nan_to_num(np.asarray(v, dtype=float)), d).tolist()

# ====================================================================== fusée 6 DDL
if any(x in parties for x in ('batteries', 'echecs', 'horizon', 'grille')):
    from fusee_rl import params
    from fusee_rl import dynamique as dy
    from fusee_rl import env as E
    from fusee_rl.controle import baselines as B
    from fusee_rl.controle import evaluation as Ev
    from fusee_rl.controle import mpc as M
    from fusee_rl.rl import politique as Pol
    P, PL, SOURCE = params.charger()
    GRAINE_TEST, N_TEST = 20261203, 1000
    E_ = os.path.join(RAC, 'experiences', 'resultats_e')
    POL = dict(amortie48=os.path.join(E_, 'amortie48', 'politique.npz'), ppo=os.path.join(E_, 'ppo_affine', 'politique_dernier.npz'))
    METHODES = {'cascade': lambda: B.Cascade(P), 'lqr': lambda: B.LQR(P), 'guidage': lambda: B.Guidage(P), 'mpc': lambda: M.MPC(P)}
    for nom, f in POL.items():
        METHODES[nom] = (lambda f=f, nom=nom: Pol.Politique(P, Pol.charger(f), nom=nom))

    _poussee = jax.jit(jax.vmap(lambda x, a, v, p: jnp.sum(dy.derivee(x, E.action_vers_commande(a, p), v, p, aux=True)[1]['T']),
                                in_axes=(0, 0, 0, None)))

    def classe(m, i):
        if Ev.succes(m)[i]:
            return 'succes'
        xy, vz, vxy, incl, om = Ev.grandeurs_contact(m)
        if m['perte'][i]: return 'perte_de_controle'
        if m['ecrase'][i]: return 'ecrase'
        if m['bascule'][i]: return 'bascule'
        if not m['contact'][i]: return 'delai'
        if xy[i] > Ev.SEUILS['xy']: return 'hors_cible'
        if abs(vz[i]) > Ev.SEUILS['vz'] or vxy[i] > Ev.SEUILS['vxy']: return 'trop_dur'
        return 'incline_ou_rotation'

    def extraire(m, tr, sc, k):
        """Trace 3D de l'épisode k (20 Hz), coupée 1 s après le contact ou à la perte de contrôle."""
        x, a, vent = tr['x'][k], tr['a'][k], tr['vent'][k]
        t = 0.05 * (np.arange(len(x)) + 1)
        q = x[:, 6:10]
        incl = np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1, 1)))
        fin = len(x)
        if m['contact'][k]:
            fin = min(fin, int((m['t_contact'][k] + 1.0) / 0.05))
        perdu = np.where((incl > 60) | ~np.all(np.isfinite(x), 1))[0]
        if len(perdu):
            fin = min(fin, int(perdu[0]) + 1)
        sl = slice(0, max(fin, 2))
        p = jax.tree_util.tree_map(lambda v: jnp.asarray(v[k]), sc['p'])
        xs = np.nan_to_num(x[sl])
        T = np.asarray(_poussee(jnp.asarray(xs), jnp.asarray(np.nan_to_num(a[sl])), jnp.asarray(np.nan_to_num(vent[sl])), p))
        xy, vz, vxy, inc, om = Ev.grandeurs_contact(m)
        return dict(succes=bool(Ev.succes(m)[k]), classe=classe(m, k),
                    t_contact=round(float(m['t_contact'][k]), 3) if m['contact'][k] else None,
                    toucher=dict(x=round(float(m['x_contact'][k][0]), 3), y=round(float(m['x_contact'][k][1]), 3),
                                 xy=round(float(xy[k]), 3), vz=round(float(vz[k]), 3), vxy=round(float(vxy[k]), 3),
                                 incl=round(float(inc[k]), 2)) if m['contact'][k] else None,
                    t=r(t[sl], 2), pos=r(xs[:, 0:3], 3), q=r(q[sl], 4), cardan=r(np.degrees(xs[:, 13:15]), 2),
                    regimes=r(xs[:, 17:19], 0), gaz=r(a[sl, 2:4], 3), poussee=r(T, 2), vent=r(vent[sl, 0:2], 2))

    def tirer(bat):
        return Ev.tirer_scenarios(jax.random.PRNGKey(GRAINE_TEST + Ev.BATTERIES.index(bat)), N_TEST, bat, P, PL)

    def sous(sc, idx):
        return jax.tree_util.tree_map(lambda v: v[np.asarray(idx)], sc)

    def info_ep(sc, k, i):
        return dict(indice=int(i), depart=dict(pos=r(sc['pos'][k]), vel=r(sc['vel'][k])),
                    vent_moyen=r(sc['vent_moyen'][k], 2), masse_kg=round(float(sc['p']['masse'][k]), 4))

    def succes_ref(bat, m):
        for d in ('resultats_d', 'resultats_e'):
            f = os.path.join(RAC, 'experiences', d, 'brut', '%s__%s.npz' % (bat, m))
            if os.path.exists(f):
                return np.asarray(Ev.succes(dict(np.load(f))), bool)
        return None

    def episodes_s(bat):
        f = os.path.join(RAC, 'experiences', 'resultats_s', 'batteries_%s.json.gz' % bat)
        return [e['indice'] for e in json.load(gzip.open(f, 'rt'))['episodes']]

    meta = dict(params=SOURCE, graine_test=GRAINE_TEST, frequence_Hz=20, repere='monde : z vers le haut, origine = cible ; '
                'q = quaternion corps -> monde (w, x, y, z), axe z du corps vers le nez ; pos = CdG ; cardan (deg) : dx autour '
                'de x_B (cadre), dy autour de y du cadre (bloc moteur) ; regimes (rad/s) : hélice haute, basse',
                date=time.strftime('%Y-%m-%d %H:%M'), longueur_bras_cdg_m=float(np.asarray(P.get('l_cdg', np.nan))) if 'l_cdg' in P else None)

if 'batteries' in parties:
    for bat in args.batteries.split(','):
        idx = episodes_s(bat)
        idx += [i for i in range(200) if i not in idx][:max(0, args.n_ep - len(idx))]
        sc = sous(tirer(bat), idx)
        eps = [dict(info_ep(sc, k, i), methodes={}) for k, i in enumerate(idx)]
        for nom, fab in METHODES.items():
            t0 = time.time()
            m, tr = Ev.simuler(fab(), sc, P, PL, trace=True, pas_trace=5)
            ref = succes_ref(bat, nom)
            for k, i in enumerate(idx):
                e = extraire(m, tr, sc, k)
                e['coherent'] = None if ref is None else bool(ref[i] == e['succes'])
                eps[k]['methodes'][nom] = e
            print('%-10s %-9s %d/%d succès (%.0f s)' % (bat, nom, int(Ev.succes(m).sum()), len(idx), time.time() - t0), flush=True)
        ecrire('batteries_%s.json' % bat, dict(batterie=bat, meta=meta, episodes=eps))

if 'echecs' in parties:
    RF = os.path.join(RAC, 'experiences', 'resultats_f')
    cas = []
    def ajouter(bat, idx, categorie, explication):
        sc = sous(tirer(bat), idx)
        res = {}
        for nom, oracle in (('mpc', False), ('mpc_etat_vrai', True), ('amortie48', False)):
            ctrl = M.MPC(P) if nom.startswith('mpc') else METHODES[nom]()
            m, tr = Ev.simuler(ctrl, sc, P, PL, oracle=oracle, trace=True, pas_trace=5)
            res[nom] = [extraire(m, tr, sc, k) for k in range(len(idx))]
        for k, i in enumerate(idx):
            cas.append(dict(info_ep(sc, k, i), batterie=bat, categorie=categorie, explication=explication,
                            methodes={n: res[n][k] for n in res}))
        print('échecs', bat, categorie, idx, flush=True)
    o = dict(np.load(os.path.join(RF, 'oracle', 'U-etats.npz'), allow_pickle=True))
    s_mpc = succes_ref('U-etats', 'mpc')
    imp = o['impossible'].astype(bool) & o.get('impossible_vertical', o['impossible']).astype(bool) & ~o['faisable'] & ~s_mpc
    ajouter('U-etats', [int(i) for i in np.where(imp)[0][:2]], 'impossible',
            'certificat physique : même à poussée maximale, le freinage vertical ne suffit pas avant le sol')
    for bat, cat in (('U-capteurs', 'estimation'), ('U-modele', 'modele'), ('U-vent', 'anticipation')):
        o = dict(np.load(os.path.join(RF, 'oracle', bat + '.npz'), allow_pickle=True))
        s = succes_ref(bat, 'mpc')
        sv = np.asarray(Ev.succes(dict(np.load(os.path.join(RF, 'brut_info', '%s__mpc__etat_vrai.npz' % bat)))), bool)
        if cat == 'estimation':
            sel = ~s & sv
            expl = 'raté avec l\'état estimé, réussi avec l\'état vrai : les capteurs dégradés suffisent à faire échouer'
        elif cat == 'modele':
            sel = ~s & ~sv & o['f_mpc'].astype(bool)
            expl = 'raté même avec l\'état vrai, réussi par un MPC qui connaît les paramètres vrais : le modèle est faux'
        else:
            sel = ~s & ~sv & ~o['f_mpc'].astype(bool)
            expl = 'raté même avec l\'état vrai et la perturbation présente : il faudrait connaître les rafales à venir'
        ajouter(bat, [int(i) for i in np.where(sel)[0][:2]], cat, expl)
    ecrire('echecs.json', dict(meta=meta, cas=cas))


if 'horizon' in parties:
    idx = episodes_s('V')
    sc = sous(tirer('V'), idx)
    eps = [dict(info_ep(sc, k, i), horizons={}) for k, i in enumerate(idx)]
    sc_v = tirer('V')
    for N in [int(x) for x in args.horizons.split(',')]:
        t0 = time.time()
        nm = 'mpc' if N == 20 else 'mpc_N%d' % N
        ref = succes_ref('V', nm)
        f_eval = os.path.join(BRUT_SITE, 'V__%s.npz' % nm)
        if ref is None:          # horizon absent du volet commande optimale : évaluation complète, 1 000 épisodes appariés de V
            if not os.path.exists(f_eval):
                me, _ = Ev.simuler(M.MPC(P, N=N), sc_v, P, PL)
                np.savez_compressed(f_eval, **me)
                print('horizon N=%d : 1 000 épisodes, succès %.3f (%.0f s)' % (N, Ev.succes(me).mean(), time.time() - t0), flush=True)
            ref = np.asarray(Ev.succes(dict(np.load(f_eval))), bool)
        m, tr = Ev.simuler(M.MPC(P, N=N), sc, P, PL, trace=True, pas_trace=5)
        for k, i in enumerate(idx):
            e = extraire(m, tr, sc, k)
            e['coherent'] = None if ref is None else bool(ref[i] == e['succes'])
            eps[k]['horizons'][str(N)] = e
        print('horizon N=%d : %d/%d succès (%.0f s)' % (N, int(Ev.succes(m).sum()), len(idx), time.time() - t0), flush=True)
    ecrire('horizon.json', dict(batterie='V', pas_s=0.04, meta=meta, episodes=eps))

if 'grille' in parties:
    vits = [float(v) for v in args.vitesses_deg_s.split(',')]
    vents = [float(v) for v in args.vents.split(',')]
    base = sous(tirer('V'), list(range(args.n_grille)))
    combos = [(iv, iw, ke) for iv in range(len(vits)) for iw in range(len(vents)) for ke in range(args.n_grille)]
    sc = sous(base, [c[2] for c in combos])
    vmax = jnp.radians(jnp.array([vits[c[0]] for c in combos]))
    vm = jnp.array([vents[c[1]] for c in combos])
    dirv = jnp.arctan2(base['vent_moyen'][:, 1], base['vent_moyen'][:, 0])[np.array([c[2] for c in combos])]
    p = dict(sc['p'])
    p['servo_vitesse_max'] = vmax.astype(p['servo_vitesse_max'].dtype)
    p['vent_sigma'] = (0.15 * vm).astype(p['vent_sigma'].dtype)
    sc = dict(sc, p=p, vent_moyen=jnp.stack([vm * jnp.cos(dirv), vm * jnp.sin(dirv), 0.0 * vm], 1).astype(sc['vent_moyen'].dtype))
    res = {}
    for nom in ('mpc', 'amortie48', 'lqr'):
        t0 = time.time()
        m, tr = Ev.simuler(METHODES[nom](), sc, P, PL, trace=True, pas_trace=5)
        res[nom] = [extraire(m, tr, sc, k) if combos[k][2] < 3 else dict(succes=bool(Ev.succes(m)[k])) for k in range(len(combos))]
        print('grille %-9s %d/%d succès (%.0f s)' % (nom, int(Ev.succes(m).sum()), len(combos), time.time() - t0), flush=True)
    cases = [dict(vitesse_deg_s=vits[iv], vent_m_s=vents[iw], episode=ke, direction_vent_deg=round(float(np.degrees(dirv[k])), 1),
                  methodes={n: res[n][k] for n in res}) for k, (iv, iw, ke) in enumerate(combos) if ke < 3]
    comptes = {n: [[int(sum(res[n][k]['succes'] for k, c in enumerate(combos) if c[0] == iv and c[1] == iw)) for iw in range(len(vents))]
                   for iv in range(len(vits))] for n in res}
    ecrire('grille.json', dict(batterie_de_base='V', vitesses_deg_s=vits, vents_m_s=vents, n_episodes=args.n_grille, meta=meta,
                               note='système simulé modifié (servo_vitesse_max, vent moyen, vent_sigma = 0,15 × vent) ; contrôleurs nominaux',
                               comptes=comptes, cases=cases))

# ====================================================================== étage réutilisable (modèle plan)
if 'etage' in parties:
    from fusee_rl.etage import modele as Mo, evaluation as EvH, simulation_h as Sh, batteries as Bt
    sys.path.insert(0, os.path.join(RAC, 'experiences'))
    import h_evaluation as He
    p = Mo.charger()
    RH = os.path.join(RAC, 'experiences', 'resultats_h')
    retenue = 'amortie_elargie_' + json.load(open(os.path.join(RH, 'tableau.json')))['retenue'][0]
    METH_H = ['convexe', 'cascade_E', 'expert_v3', retenue]

    def trace_h(s, u, m, k):
        s = np.asarray(s[k]); fin = len(s)
        z = s[:, 1]
        if np.any(z <= EvH.H_CONTACT):
            fin = int(np.argmax(z <= EvH.H_CONTACT)) + 1
        perdu = np.where(np.abs(s[:, 4]) > np.radians(60))[0]
        if len(perdu):
            fin = min(fin, int(perdu[0]) + 1)
        s = s[:fin]
        su = EvH.succes(m)
        return dict(succes=bool(su[k]), ergols=round(float(m['ergols'][k]), 1), t_fin=round(float(m['t'][k]), 2),
                    dt=EvH.DT * 2, x=r(s[:, 0], 2), z=r(s[:, 1], 2), vx=r(s[:, 2], 2), vz=r(s[:, 3], 2),
                    theta=r(np.degrees(s[:, 4]), 2), delta=r(np.degrees(s[:, 6]), 2), poussee_kN=r(s[:, 7] / 1e3, 2), masse=r(s[:, 8], 1))

    out = dict(meta=dict(modele='plan (x horizontal, z vertical, tangage θ) ; état [x, z, vx, vz, θ, ω, δ, T, m] ; θ > 0 : nez vers +x ; '
                         'poussée dans le monde T [sin(θ+δ), cos(θ+δ)]', parametres='params/etage_callisto.json',
                         date=time.strftime('%Y-%m-%d %H:%M'), T_min_kN=float(p['T_min']) / 1e3, T_max_kN=float(p['T_max']) / 1e3,
                         retenue=retenue), benchmark={}, batteries={})
    # cas publié de Lee & Lee (2023), mêmes hypothèses que h_benchmark.py, 1 tirage de bruit (graine 1)
    s0 = jnp.array([np.hypot(50, 50), 600.0, -np.hypot(10, 10), -60.0, 0.0, 0.0, 0.0, float(p['T_min']), 4000.0], jnp.float32)
    q = dict(p, k_T=jnp.float32(1.0), k_vit=jnp.float32(1.0), k_l=jnp.float32(1.0), k_J=jnp.float32(1.0), k_aero=jnp.float32(1.0))
    scb = (jnp.tile(s0, (1, 1)), {k: jnp.full((1,), v, jnp.float32) for k, v in q.items()}, jnp.zeros(1), jnp.tile(jnp.array([0.0, 1.0, 0.0]), (1, 1)))
    for nom in METH_H:
        ctrl = He.fabrique(nom, p)
        m, tr = Sh.simuler_gen(lambda ex, q_, v, r_, c=ctrl: c, scb, p, graine=1, trace=True, pas_trace=2, t_max=40.0)
        out['benchmark'][nom] = trace_h(tr['s'], tr['u'], m, 0)
        print('étage benchmark', nom, out['benchmark'][nom]['succes'], out['benchmark'][nom]['ergols'], flush=True)
    for bat in ('vu', 'U-poussee', 'U-tout'):
        n = 1000
        sc = Bt.tirer(jax.random.PRNGKey(Bt.GRAINE_TEST_H), n, bat, p)
        keys = jax.random.split(jax.random.PRNGKey(Bt.GRAINE_TEST_H), n)
        idx = np.arange(3)
        scs = jax.tree_util.tree_map(lambda v: v[idx], sc)
        out['batteries'][bat] = dict(indices=idx.tolist(), methodes={})
        for nom in METH_H:
            ctrl = He.fabrique(nom, p)
            m, tr = Sh.simuler_gen(lambda ex, q_, v, r_, c=ctrl: c, scs, p, trace=True, pas_trace=2, keys=keys[idx])
            ref = np.asarray(EvH.succes(dict(np.load(os.path.join(RH, 'brut', '%s__%s.npz' % (bat, nom))))), bool)
            L = []
            for k in range(len(idx)):
                e = trace_h(tr['s'], tr['u'], m, k)
                e['coherent'] = bool(ref[idx[k]] == e['succes'])
                L.append(e)
            out['batteries'][bat]['methodes'][nom] = L
            print('étage', bat, nom, [e['succes'] for e in L], flush=True)
    ecrire('etage.json', out)
    Cx.fermer_pool()
print('fini', time.strftime('%H:%M'))
