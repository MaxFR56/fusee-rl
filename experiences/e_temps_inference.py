#!/usr/bin/env python3
"""Volet apprentissage — coût d'une décision de la politique apprise (faisabilité sur l'ESP32-S3), comparé au MPC de D.

- réseau seul : numpy (1 échantillon, CPU), et C compilé (gcc -O2, même code que pour l'ESP32 : export
  resultats/politique_esp32.h + .c) ; vérification C = numpy ;
- décision complète (caractéristiques + réseau + PI de roulis + mixeur + toucher, et observateur de perturbation à
  25 Hz) : JAX jit sur CPU, et opérations flottantes (analyse de coût XLA) ;
- ESP32-S3 : même hypothèse que D (50 MFLOP/s effectifs ; à mesurer sur la carte).
Sortie : experiences/resultats_e/temps_inference.json
"""
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
import jax.numpy as jnp
import numpy as np

from fusee_rl import dynamique as dy
from fusee_rl import env as E
from fusee_rl import params
from fusee_rl.rl import politique as Pol

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(RAC, 'experiences', 'resultats_e')
EXPORT = os.path.join(RAC, 'resultats')
os.makedirs(EXPORT, exist_ok=True)
MFLOPS_ESP32 = 50.0
P, PL, _ = params.charger()
cpu = jax.devices('cpu')[0]
pols = dict(kv.split('=') for kv in sys.argv[1].split(',')) if len(sys.argv) > 1 else {
    'amortie': 'experiences/resultats_e/amortie64/politique.npz'}


def chrono(f, *a, n=2000):
    r = f(*a)
    jax.block_until_ready(r)
    t = time.perf_counter()
    for _ in range(n):
        r = f(*a)
    jax.block_until_ready(r)
    return (time.perf_counter() - t) / n


def flops(f, *a):
    ca = jax.jit(f).lower(*a).compile().cost_analysis()
    ca = ca[0] if isinstance(ca, (list, tuple)) else ca
    return float(ca.get('flops', float('nan')))


def mlp_numpy(couches, mu, sig, f):
    x = (f - mu) / sig
    for w, b in couches[:-1]:
        x = np.tanh(x @ w + b)
    w, b = couches[-1]
    return x @ w + b


def exporter_c(nom, pp):
    """En-tête C (poids float32) + fonction d'inférence portable (ESP32-S3 : FPU simple précision)."""
    cs = [(np.asarray(c['w'], np.float32), np.asarray(c['b'], np.float32)) for c in pp['couches']]
    L = []
    L.append('/* Politique %s (volet apprentissage, fusee-rl) : MLP %s, tanh, généré par experiences/e_temps_inference.py */' % (
        nom, '-'.join([str(cs[0][0].shape[0])] + [str(w.shape[1]) for w, _ in cs])))
    L.append('#pragma once')
    L.append('#define POL_%s_N_IN %d' % (nom.upper(), cs[0][0].shape[0]))
    L.append('#define POL_%s_N_OUT %d' % (nom.upper(), cs[-1][0].shape[1]))
    arr = lambda n, a: 'static const float %s[%d] = {%s};' % (n, a.size, ', '.join('%.8ef' % v for v in a.ravel()))
    L.append(arr('pol_%s_mu' % nom, np.asarray(pp['mu'], np.float32)))
    L.append(arr('pol_%s_sig' % nom, np.asarray(pp['sigma'], np.float32)))
    for i, (w, b) in enumerate(cs):
        L.append(arr('pol_%s_w%d' % (nom, i), w.T.copy()))      # ligne = neurone de sortie
        L.append(arr('pol_%s_b%d' % (nom, i), b))
    h = os.path.join(EXPORT, 'politique_%s.h' % nom)
    open(h, 'w').write('\n'.join(L) + '\n')
    tailles = [cs[0][0].shape[0]] + [w.shape[1] for w, _ in cs]
    C = ['#include <math.h>', '#include "politique_%s.h"' % nom,
         'static void couche(const float *w, const float *b, const float *x, float *y, int n_in, int n_out, int act) {',
         '  for (int j = 0; j < n_out; j++) { float s = b[j]; const float *wj = w + j * n_in;',
         '    for (int i = 0; i < n_in; i++) s += wj[i] * x[i]; y[j] = act ? tanhf(s) : s; } }',
         'void politique_%s(const float *f, float *sortie) {' % nom,
         '  float a[%d], b[%d];' % (max(tailles), max(tailles)),
         '  for (int i = 0; i < %d; i++) a[i] = (f[i] - pol_%s_mu[i]) / pol_%s_sig[i];' % (tailles[0], nom, nom)]
    src, dst = 'a', 'b'
    for i in range(len(cs)):
        last = i == len(cs) - 1
        C.append('  couche(pol_%s_w%d, pol_%s_b%d, %s, %s, %d, %d, %d);' % (
            nom, i, nom, i, src, 'sortie' if last else dst, tailles[i], tailles[i + 1], 0 if last else 1))
        src, dst = dst, src
    C.append('}')
    c = os.path.join(EXPORT, 'politique_%s.c' % nom)
    open(c, 'w').write('\n'.join(C) + '\n')
    return h, c, tailles


out = dict(hypothese_esp32_MFLOPS=MFLOPS_ESP32, cpu=str(cpu), politiques={})
rng = np.random.default_rng(0)
for nom, f in pols.items():
    pp = Pol.charger(os.path.join(RAC, f))
    couches = [(np.asarray(c['w']), np.asarray(c['b'])) for c in pp['couches']]
    mu, sig = np.asarray(pp['mu']), np.asarray(pp['sigma'])
    F = (mu + sig * rng.standard_normal((200, Pol.N_ENTREES))).astype(np.float32)
    t = time.perf_counter()
    for i in range(20000):
        mlp_numpy(couches, mu, sig, F[i % 200])
    t_np = (time.perf_counter() - t) / 20000
    # C compilé
    h, c, tailles = exporter_c(nom, pp)
    test = os.path.join('/tmp', 'test_pol_%s.c' % nom)
    open(test, 'w').write('#include <stdio.h>\n#include <time.h>\nvoid politique_%s(const float*, float*);\n'
                          'int main(){float f[%d],o[3];double s=0;int n=0;while(scanf("%%f",&f[n%%%d])==1){n++;if(n%%%d==0){'
                          'politique_%s(f,o);printf("%%.7g %%.7g %%.7g\\n",o[0],o[1],o[2]);}}'
                          'struct timespec a,b;clock_gettime(CLOCK_MONOTONIC,&a);for(int k=0;k<200000;k++){f[k%%%d]+=1e-7f;politique_%s(f,o);s+=o[0];}'
                          'clock_gettime(CLOCK_MONOTONIC,&b);fprintf(stderr,"%%.4f %%g\\n",((b.tv_sec-a.tv_sec)*1e9+(b.tv_nsec-a.tv_nsec))/200000.0/1000.0,s);return 0;}\n'
                          % (nom, Pol.N_ENTREES, Pol.N_ENTREES, Pol.N_ENTREES, nom, Pol.N_ENTREES, nom))
    exe = '/tmp/test_pol_%s' % nom
    subprocess.run(['gcc', '-O2', '-o', exe, test, c, '-I', EXPORT, '-lm'], check=True)
    pr = subprocess.run([exe], input='\n'.join(' '.join('%.8g' % v for v in r) for r in F[:50]), capture_output=True, text=True)
    yc = np.array([[float(v) for v in l.split()] for l in pr.stdout.strip().split('\n')])
    yn = np.array([mlp_numpy(couches, mu, sig, r) for r in F[:50]])
    t_c_us = float(pr.stderr.split()[0])
    # décision complète en JAX (CPU)
    with jax.default_device(cpu):
        ctrl = Pol.Politique(P, jax.device_put(pp, cpu))
        w0, _ = E.gaz_stationnaire(P, 0.9)
        x = jax.device_put(jnp.concatenate([dy.etat_initial(pos=(3.0, -2.0, 8.0), vel=(0.5, 0.0, -1.0), w=tuple(np.asarray(w0)), soc=0.9)[:19], jnp.zeros(1)]), cpu)
        Vb = jnp.float32(22.0)
        st = ctrl.init(x, Vb)
        f_r = jax.jit(lambda st, x: ctrl.rapide(st, x, Vb, 0.0, 0))
        f_l = jax.jit(lambda st, x: ctrl.lent(st, x, Vb, 0.0))
        f_c = jax.jit(lambda st, x: ctrl.commande(st, x, Vb))
        t_r, t_l = chrono(f_r, st, x), chrono(f_l, st, x)
        fl_r, fl_l, fl_c = flops(lambda st, x: ctrl.rapide(st, x, Vb, 0.0, 0), st, x), flops(lambda st, x: ctrl.lent(st, x, Vb, 0.0), st, x), \
            flops(lambda st, x: ctrl.commande(st, x, Vb), st, x)
    fl_mlp = Pol.n_flop(pp)
    fl_moy = fl_r + fl_l / 4
    r = dict(architecture='-'.join(map(str, tailles)), n_parametres=Pol.n_parametres(pp),
             memoire_poids_ko=4 * (Pol.n_parametres(pp) + 2 * Pol.N_ENTREES) / 1024,
             reseau_flop=fl_mlp, reseau_numpy_us=1e6 * t_np, reseau_C_gcc_O2_us=t_c_us,
             ecart_C_numpy_max=float(np.max(np.abs(yc - yn))),
             decision_100Hz_jax_cpu_us=1e6 * t_r, observateur_25Hz_jax_cpu_us=1e6 * t_l,
             decision_100Hz_flop_xla=fl_r, commande_seule_flop_xla=fl_c, observateur_25Hz_flop_xla=fl_l,
             flop_moyen_par_pas_10ms=fl_moy,
             esp32_reseau_ms=fl_mlp / (MFLOPS_ESP32 * 1e3), esp32_decision_ms=fl_moy / (MFLOPS_ESP32 * 1e3),
             export_c=[os.path.relpath(h, RAC), os.path.relpath(c, RAC)])
    out['politiques'][nom] = r
    print(nom, json.dumps(r, indent=1, ensure_ascii=False))
td = os.path.join(RAC, 'experiences', 'resultats_d', 'temps_calcul.json')
if os.path.exists(td):
    out['reference_d'] = json.load(open(td))
json.dump(out, open(os.path.join(RES, 'temps_inference.json'), 'w'), indent=1, ensure_ascii=False)
