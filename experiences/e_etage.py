#!/usr/bin/env python3
"""Étage réutilisable de classe CALLISTO (modèle plan) : expert hiérarchique (guidage iLQR à durée
libre + attitude), politique amortie par clonage + DAgger, évaluation appariée vu / non vu (N = 1000, graine de test
20261303 + indice, jamais utilisée pour régler), McNemar, temps de calcul.

  XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python experiences/e_etage.py
Sorties : experiences/resultats_e/etage/ (journal.json, evaluation.json, brut/*.npz, politique.npz)
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax, jax.numpy as jnp, numpy as np
from fusee_rl.controle.evaluation import mcnemar
from fusee_rl.etage import modele as Mo, guidage as Gd, evaluation as Ev, politique as PE
from fusee_rl.rl import amortissement as A, politique as Pol

ap = argparse.ArgumentParser()
ap.add_argument('--n_ep', type=int, default=1024)
ap.add_argument('--iters', type=int, default=4)
ap.add_argument('--n_test', type=int, default=1000)
ap.add_argument('--n_val', type=int, default=500)
ap.add_argument('--cache', default='64,64')
ap.add_argument('--etapes', default='expert,dagger,test')
args = ap.parse_args()
RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(RAC, 'experiences', 'resultats_e', 'etage')
BRUT = os.path.join(OUT, 'brut')
os.makedirs(BRUT, exist_ok=True)
p = Mo.charger()
expert = Gd.GuidageEtage(p)
GV = 7777
fj = os.path.join(OUT, 'evaluation.json')
res = json.load(open(fj)) if os.path.exists(fj) else dict(resultats={}, mcnemar={})
res['meta'] = dict(graine_test=Ev.GRAINE_TEST, n=args.n_test, seuils=Mo.SEUILS, params='params/etage_callisto.json',
                   date=time.strftime('%Y-%m-%d %H:%M'))


def test(nom, ctrl):
    for i, bat in enumerate(Ev.BATTERIES):
        t0 = time.time()
        sc = Ev.tirer_scenarios(jax.random.PRNGKey(Ev.GRAINE_TEST + i), args.n_test, bat, p)
        m, _ = Ev.simuler(ctrl, sc, p, graine=Ev.GRAINE_TEST + i)
        np.savez_compressed(os.path.join(BRUT, '%s__%s.npz' % (bat, nom)), **m)
        r = Ev.resumer(m)
        r['duree_calcul_s'] = time.time() - t0
        res['resultats']['%s__%s' % (bat, nom)] = r
        print('%-7s %-10s succès %5.1f %% [%4.1f-%4.1f]  ergols %.0f kg  |x| %.2f m  vz %.2f  (%.0f s)' % (
            bat, nom, 100 * r['succes'][0], 100 * r['succes'][1], 100 * r['succes'][2], r['ergols_kg'][0], r['x_abs_moy'][0],
            r['vz_moy'][0], r['duree_calcul_s']), flush=True)
        json.dump(res, open(fj, 'w'), indent=1, ensure_ascii=False, default=float)


def collecter(ctrl, graine, n, bat='vu'):
    sc = Ev.tirer_scenarios(jax.random.PRNGKey(graine), n, bat, p)
    m, tr = Ev.simuler(ctrl, sc, p, enregistrer=PE.enregistrer, graine=graine)
    a = tr['actif'].reshape(-1)
    F = tr['f'].reshape(-1, PE.N_ENTREES)[a][::2]
    Y = tr['y'].reshape(-1, PE.N_SORTIES)[a][::2]
    ok = np.all(np.isfinite(F), 1) & np.all(np.isfinite(Y), 1)
    return F[ok], Y[ok], m


def valider(pp):
    sc = Ev.tirer_scenarios(jax.random.PRNGKey(GV), args.n_val, 'vu', p)
    m, _ = Ev.simuler(PE.PolitiqueEtage(p, pp), sc, p, graine=GV)
    r = Ev.resumer(m)
    print('   validation vu (graine %d) : %.1f %% [%.1f-%.1f], ergols %.0f kg' % (GV, 100 * r['succes'][0], 100 * r['succes'][1],
                                                                             100 * r['succes'][2], r['ergols_kg'][0]), flush=True)
    return r


etapes = args.etapes.split(',')
if 'expert' in etapes:
    test('expert', expert)
if 'expert_v2' in etapes:          # corrigé APRÈS avoir vu non_vu (h_courbe) : ne vaut pas comme résultat « non vu »
    test('expert_v2', Gd.GuidageEtage(p, h_courbe=300.0))
    for bat in Ev.BATTERIES:
        a = Ev.succes(dict(np.load(os.path.join(BRUT, '%s__expert_v2.npz' % bat))))
        x = Ev.succes(dict(np.load(os.path.join(BRUT, '%s__expert.npz' % bat))))
        b, c, pv = mcnemar(a, x)
        res['mcnemar']['%s__expert_v2_vs_expert' % bat] = dict(v2_seul=b, v1_seul=c, p=pv)
    json.dump(res, open(fj, 'w'), indent=1, ensure_ascii=False, default=float)
if 'dagger' in etapes:
    t_d = time.time()
    journal = dict(args=vars(args), iterations=[])
    Fs, Ys = [], []
    for b, bruit in enumerate((0.0, 0.1)):
        F, Y, m = collecter(PE.Melange(p, expert, bruit=bruit, graine=b), 7000 + b, args.n_ep // 2)
        print('it 0 expert (bruit %.1f) : %d échantillons, succès %.1f %%' % (bruit, len(F), 100 * Ev.succes(m).mean()), flush=True)
        Fs.append(F); Ys.append(Y)
    F, Y = np.concatenate(Fs), np.concatenate(Ys)
    mu, sig = A.normalisation(F)
    cache = tuple(int(c) for c in args.cache.split(','))
    pp = dict(couches=Pol.init_mlp(jax.random.PRNGKey(0), cache, n_in=PE.N_ENTREES, n_out=PE.N_SORTIES), mu=mu, sigma=sig)
    pp, h = A.entrainer(pp, F, Y, epochs=60, lot=2048, poids=(1.0, 1.0))
    r = valider(pp)
    Pol.sauver(os.path.join(OUT, 'politique_it0.npz'), pp)
    journal['iterations'].append(dict(it=0, n=int(len(F)), validation=r))
    best = (r['succes'][0], 0)
    for it in range(1, args.iters + 1):
        Fn, Yn, m = collecter(PE.Melange(p, expert, params=pp, eleve=True, graine=10 + it), 7100 + it, args.n_ep)
        F, Y = np.concatenate([F, Fn]), np.concatenate([Y, Yn])
        print('it %d : élève %.1f %%, %d échantillons' % (it, 100 * Ev.succes(m).mean(), len(F)), flush=True)
        pp, h = A.entrainer(pp, F, Y, epochs=25, lot=2048, lr=5e-4, graine=it, poids=(1.0, 1.0))
        r = valider(pp)
        Pol.sauver(os.path.join(OUT, 'politique_it%d.npz' % it), pp)
        journal['iterations'].append(dict(it=it, n=int(len(F)), succes_eleve=float(Ev.succes(m).mean()), validation=r))
        if r['succes'][0] >= best[0]:
            best = (r['succes'][0], it)
        json.dump(journal, open(os.path.join(OUT, 'journal.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    journal['retenue'] = best[1]
    journal['duree_s'] = time.time() - t_d
    import shutil
    shutil.copy(os.path.join(OUT, 'politique_it%d.npz' % best[1]), os.path.join(OUT, 'politique.npz'))
    json.dump(journal, open(os.path.join(OUT, 'journal.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    print('retenue : itération', best[1])
if 'test' in etapes:
    pp = Pol.charger(os.path.join(OUT, 'politique.npz'))
    test('amortie', PE.PolitiqueEtage(p, pp))
    for bat in Ev.BATTERIES:
        a = Ev.succes(dict(np.load(os.path.join(BRUT, '%s__amortie.npz' % bat))))
        x = Ev.succes(dict(np.load(os.path.join(BRUT, '%s__expert.npz' % bat))))
        b, c, pv = mcnemar(a, x)
        res['mcnemar']['%s__amortie_vs_expert' % bat] = dict(politique_seule=b, expert_seul=c, p=pv)
        print('McNemar %s : amortie seule %d, expert seul %d, p = %.2g' % (bat, b, c, pv))
    json.dump(res, open(fj, 'w'), indent=1, ensure_ascii=False, default=float)
if 'traces' in etapes:             # traces JSON pour le site (6 épisodes de test par batterie, 4 Hz)
    pp = Pol.charger(os.path.join(OUT, 'politique.npz'))
    ctrls = dict(expert=expert, expert_v2=Gd.GuidageEtage(p, h_courbe=300.0), amortie=PE.PolitiqueEtage(p, pp))
    os.makedirs(os.path.join(RAC, 'resultats'), exist_ok=True)
    for i, bat in enumerate(Ev.BATTERIES):
        sc = Ev.tirer_scenarios(jax.random.PRNGKey(Ev.GRAINE_TEST + i), args.n_test, bat, p)
        idx = np.arange(6)
        scs = jax.tree_util.tree_map(lambda a: a[idx], sc)
        eps = [dict(indice=int(k), depart=np.round(np.asarray(scs[0][j]), 3).tolist(), vent=round(float(scs[2][j]), 2), methodes={})
               for j, k in enumerate(idx)]
        for nom, c in ctrls.items():
            m, tr = Ev.simuler(c, scs, p, trace=True, pas_trace=5, graine=Ev.GRAINE_TEST + i)
            ok = Ev.succes(m)
            for j in range(len(idx)):
                s, u = tr['s'][j], tr['u'][j]
                fin = int(np.argmax(s[:, 1] <= Ev.H_CONTACT)) + 1 if np.any(s[:, 1] <= Ev.H_CONTACT) else len(s)
                r = lambda v, d=2: np.round(v[:fin], d).tolist()
                eps[j]['methodes'][nom] = dict(succes=bool(ok[j]), ergols_kg=round(float(m['ergols'][j]), 1),
                                               t=r(np.arange(len(s)) * Ev.DT * 5 + Ev.DT * 5), x=r(s[:, 0]), z=r(s[:, 1]), vx=r(s[:, 2]),
                                               vz=r(s[:, 3]), theta_deg=r(np.degrees(s[:, 4])), cardan_deg=r(np.degrees(s[:, 6])),
                                               poussee_kN=r(s[:, 7] / 1e3, 1), masse_kg=r(s[:, 8], 1))
        json.dump(dict(batterie=bat, unites=dict(t='s', x='m', z='m', v='m/s', angles='deg'), episodes=eps),
                  open(os.path.join(RAC, 'resultats', 'traces_etage_%s.json' % bat), 'w'), separators=(',', ':'), ensure_ascii=False)
        print('traces', bat)
if 'temps' in etapes:              # coût d'une décision : expert (résolution du guidage + suivi) contre politique
    def flops(f, *a):
        ca = jax.jit(f).lower(*a).compile().cost_analysis()
        ca = ca[0] if isinstance(ca, (list, tuple)) else ca
        return float(ca.get('flops', float('nan')))
    cpu = jax.devices('cpu')[0]
    pp = Pol.charger(os.path.join(OUT, 'politique.npz'))
    with jax.default_device(cpu):
        sc = Ev.tirer_scenarios(jax.random.PRNGKey(1), 1, 'vu', p)
        s0 = jax.device_put(sc[0][0], cpu)
        e = expert.init(s0)
        pol = PE.PolitiqueEtage(p, jax.device_put(pp, cpu))
        ep = pol.init(s0)
        fl = jax.jit(lambda e, s: expert.lent(e, s)); fr = jax.jit(lambda e, s: expert.rapide(e, s))
        gl = jax.jit(lambda e, s: pol.lent(e, s)); gr = jax.jit(lambda e, s: pol.rapide(e, s))
        def chrono(f, *a, n=50):
            jax.block_until_ready(f(*a)); t = time.perf_counter()
            for _ in range(n): r = f(*a)
            jax.block_until_ready(r); return (time.perf_counter() - t) / n
        T = dict(expert_resolution_ms_cpu=1e3 * chrono(fl, e, s0, n=10), expert_resolution_flop=flops(lambda e, s: expert.lent(e, s), e, s0),
                 expert_suivi_flop=flops(lambda e, s: expert.rapide(e, s), e, s0),
                 politique_ms_cpu=1e3 * chrono(gr, ep, s0, n=500), politique_flop=flops(lambda e, s: pol.rapide(e, s), ep, s0),
                 politique_observateur_flop=flops(lambda e, s: pol.lent(e, s), ep, s0), n_parametres=Pol.n_parametres(pp))
        T['expert_flop_par_seconde_de_vol'] = T['expert_resolution_flop'] * 10 + T['expert_suivi_flop'] * 20
        T['politique_flop_par_seconde_de_vol'] = T['politique_flop'] * 20 + T['politique_observateur_flop'] * 10
    res['temps_calcul'] = T
    print(json.dumps(T, indent=1))
    json.dump(res, open(fj, 'w'), indent=1, ensure_ascii=False, default=float)
