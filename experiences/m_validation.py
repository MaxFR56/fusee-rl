# -*- coding: utf-8 -*-
"""Volet validation : le modèle colle-t-il à la réalité ? Mesuré (banc pendule) contre simulé, erreurs chiffrées (CPU, ≈ 3 min).

  PENDULE_RL=<projet du banc> python experiences/m_validation.py --preparer
                                                  # une fois : extrait des journaux bruts du banc (non publiés) -> donnees/
  python experiences/m_validation.py              # calculs depuis donnees/ seulement -> experiences/resultats_m/validation.json

Deux validations nouvelles (les autres, régime, couple, servo, sont déjà dans donnees/identification.py) :

1. Lâchers libres du bras (14/11, moteur coupé, tête tenue dans l'axe), petit / moyen / grand.
   Modèle (donnees/pendule_lachers/ident_lachers_origine.py.txt, repris tel quel), α angle depuis le bas :
       α̈ = −ω0² sin(α − α_eq) − β α̇ − γ tanh(α̇/ε) − κ_a α̇|α̇|
   Chaque train d'oscillations est simulé depuis son premier extrême (α̇ = 0) jusqu'à ce que l'amplitude passe sous 1°.
   (a) paramètres publiés (ajustés sur les trois fichiers) : écart d'ajustement ;
   (b) validation croisée : on ajuste sur deux fichiers et on prédit le troisième, jamais vu (vraie validation).
   Erreurs : RMS (°), RMS / amplitude initiale (%), écart de période (%), écart sur l'amplitude après 10 s (%).

2. Prédiction en boucle ouverte sur des journaux d'essais en boucle fermée (politique RL du 14/11 au soir, NMPC du
   15/11) et sur l'essai de poussée en place (14/11) : depuis l'état mesuré, on impose l'angle de tête mesuré et le gaz
   envoyé, et le modèle du bras identifié le 14/11 (lâchers + tête + poussée, donnees/pendule_lachers/pendule_origine.py.txt) prédit l'angle
   du bras 0,25 / 0,5 / 1 s plus tard. Les journaux RL et NMPC n'ont servi à aucune identification de ce modèle.
   Référence naïve : extrapolation à vitesse constante (α + α̇ t), pour dire ce que le modèle apporte.
"""
import argparse, gzip, json, os, shutil, sys, time
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DL = os.path.join(RAC, 'donnees', 'pendule_lachers')
DP = os.path.join(RAC, 'donnees', 'pendule')
OUT = os.path.join(RAC, 'experiences', 'resultats_m')
PEND = os.environ.get('PENDULE_RL', 'pendule_RL')   # projet du banc (journaux bruts, non publiés ; lecture seule)
LACHERS = ['20261114_115938_lacher_petit', '20261114_121035_lacher_moyen', '20261114_122105_lacher_grand']
PARAMS = ['lachers_20261114.json', 'tete_20261114.json', 'poussee_20261114.json', 'servo_pendule_20261114.json']
DT = 0.002                     # codeur du bras : 500 Hz
EPS = 0.005                    # largeur du tanh du frottement sec (rad/s), comme ident_lachers.py
AMP_MIN = np.radians(1.0)
PAS = 2 * np.pi / 2400         # codeur 2400 pas/tour
EXCLURE = [('lacher_grand', 318, 334)]   # 14/11 : grand lâcher arrêté à la main (ident_lachers.py)
A_BRAS, G = 0.5434, 9.81       # pivot -> axe de la tête (m, CAO), pesanteur


# ------------------------------------------------------------------ préparation (une fois)
def preparer():
    os.makedirs(DL, exist_ok=True)
    src = os.path.join(PEND, 'banc', 'essais', 'donnees')
    for nom in LACHERS:
        us, pas = [], []
        for ln in open(os.path.join(src, nom + '.log'), errors='replace'):
            sp = ln.split(' ', 1)
            if len(sp) == 2 and sp[1].startswith('#C,'):
                c = sp[1].split(',')
                us.append(int(c[1])); pas.append(int(c[2]))
        us = np.unwrap(np.array(us, float), period=2 ** 32)
        t = (us - us[0]) * 1e-6
        with gzip.open(os.path.join(DL, nom + '.csv.gz'), 'wt', compresslevel=9) as fo:
            fo.write('# lâcher libre du bras du pendule (moteur coupé, tête tenue dans l\'axe), 14/11/2026, codeur 2400 pas/tour à 500 Hz\n')
            fo.write('# source : pendule_RL/banc/essais/donnees/%s.log, lignes #C (horloge µs de l\'ESP32, pas du codeur)\n' % nom)
            fo.write('t_s,pas\n')
            for a, b in zip(t, pas):
                fo.write('%.6f,%d\n' % (a, b))
        print(nom, len(t), 'échantillons')
    for f in PARAMS:   # chemins d'origine ramenés à la racine du projet du banc (pendule_RL/…)
        t = open(os.path.join(PEND, 'sim', 'params', f)).read()
        t = __import__('re').sub(r'[^"\s]*/pendule_RL/', 'pendule_RL/', t)
        open(os.path.join(DL, f), 'w').write(t)
    shutil.copy(os.path.join(PEND, 'sim', 'ident_lachers.py'), os.path.join(DL, 'ident_lachers_origine.py.txt'))
    shutil.copy(os.path.join(PEND, 'sim', 'pendule.py'), os.path.join(DL, 'pendule_origine.py.txt'))


def lire_csv(f):
    op = gzip.open if f.endswith('.gz') else open
    with op(f, 'rt') as fh:
        lignes = [l for l in fh if not l.startswith('#')]
    noms = lignes[0].strip().split(',')
    M = np.array([[float(x) for x in l.split(',')] for l in lignes[1:] if l.strip()])
    return {n: M[:, i] for i, n in enumerate(noms)}


# ------------------------------------------------------------------ 1. lâchers
def charger_lacher(nom):
    d = lire_csv(os.path.join(DL, nom + '.csv.gz'))
    a = d['pas'] * PAS
    a = (a + np.pi) % (2 * np.pi) - np.pi      # bras revenu au bas après un tour complet : même repère
    return d['t_s'], a


def trains(t, a):
    """Trains libres (repris de ident_lachers.py) : depuis l'extrême après lequel l'amplitude décroît jusqu'à l'arrêt."""
    v = savgol_filter(a, 41, 3, deriv=1, delta=DT)
    ext = np.where(np.diff(np.sign(v)) != 0)[0] + 1
    ext = [i for i in ext if abs(a[i]) > np.radians(0.6)]
    out, cur = [], []
    for i in ext:
        if cur and (t[i] - t[cur[-1]] > 1.2 or abs(a[i]) > abs(a[cur[-1]]) * 1.02):
            out.append(cur); cur = []
        cur.append(i)
    out.append(cur)
    res = []
    for c in out:
        while len(c) > 1 and np.sign(a[c[0]]) == np.sign(a[c[1]]):
            c = c[1:]
        if len(c) < 6:
            continue
        fin = next((k for k in range(len(c)) if abs(a[c[k]]) < AMP_MIN), len(c) - 1)
        if fin < 5 or abs(a[c[0]]) < np.radians(5):
            continue
        res.append((c[0], c[fin]))
    return res


def segments_lachers():
    segs = []
    for nom in LACHERS:
        t, a = charger_lacher(nom)
        for i, j in trains(t, a):
            if any(nom.endswith(n) and t1 <= t[i] <= t2 for n, t1, t2 in EXCLURE):
                continue
            if np.max(np.abs(np.diff(a[i:j]))) > 0.5:
                continue
            segs.append(dict(fichier=nom, taille=nom.rsplit('_', 1)[1], t0=float(t[i]), a=a[i:j]))
    return segs


def simuler_trains(p, a0, n):
    """RK4 à 2 ms, tous les trains en même temps (vectorisé). Renvoie (len(a0), max n)."""
    w02, bv, gc, ka, aeq, ks = p
    a, v = np.array(a0, float), np.zeros(len(a0))
    N = int(max(n)); out = np.empty((len(a0), N))

    def f(a, v):
        return -w02 * np.sin(a - aeq) - ks * (a - aeq) - bv * v - gc * np.tanh(v / EPS) - ka * v * np.abs(v)
    for k in range(N):
        out[:, k] = a
        k1a, k1v = v, f(a, v)
        k2a, k2v = v + DT / 2 * k1v, f(a + DT / 2 * k1a, v + DT / 2 * k1v)
        k3a, k3v = v + DT / 2 * k2v, f(a + DT / 2 * k2a, v + DT / 2 * k2v)
        k4a, k4v = v + DT * k3v, f(a + DT * k3a, v + DT * k3v)
        a = a + DT / 6 * (k1a + 2 * k2a + 2 * k3a + k4a)
        v = v + DT / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return out


def ajuster(segs):
    a0 = [s['a'][0] for s in segs]; n = [len(s['a']) for s in segs]

    def residus(p):
        sim = simuler_trains(p, a0, n)
        return np.concatenate([(sim[i, :n[i]] - s['a']) / np.sqrt(n[i]) / max(abs(s['a'][0]), 0.05) for i, s in enumerate(segs)])
    sol = least_squares(residus, [22.8, 0.1, 0.15, 0.005, 0.0, 0.0], bounds=([5, 0, 0, 0, -0.05, -5], [60, 5, 5, 1, 0.05, 5]),
                        x_scale=[10, 0.1, 0.1, 0.01, 0.01, 0.1])
    return sol.x


def periode(t, a):
    """Période moyenne entre passages par zéro montants (interpolés), séparés d'au moins 0,5 s (pas de faux passage)."""
    z = np.where((a[:-1] < 0) & (a[1:] >= 0))[0]
    tz = t[z] - a[z] * (t[z + 1] - t[z]) / (a[z + 1] - a[z])
    garde = [tz[0]] if len(tz) else []
    for x in tz[1:]:
        if x - garde[-1] > 0.5:
            garde.append(x)
    if len(garde) < 3:
        return np.nan
    return (garde[-1] - garde[0]) / (len(garde) - 1)


def amplitude_a(t, a, tc):
    """Amplitude (demi crête à crête) sur une période autour de tc."""
    m = (t >= tc - 0.65) & (t <= tc + 0.65)
    return 0.5 * (a[m].max() - a[m].min()) if m.sum() > 10 else np.nan


def erreurs_train(s, sim):
    a = s['a']; n = len(a); t = np.arange(n) * DT
    e = sim[:n] - a
    Pm, Ps = periode(t, a), periode(t, sim[:n])
    tc = min(10.0, t[-1] - 0.7)
    Am, As = amplitude_a(t, a, tc), amplitude_a(t, sim[:n], tc)
    return dict(rms_deg=float(np.degrees(np.sqrt(np.mean(e ** 2)))), rms_rel=float(np.sqrt(np.mean(e ** 2)) / abs(a[0])),
                amp0_deg=float(np.degrees(abs(a[0]))), duree_s=float(n * DT), periode_mes=float(Pm), periode_sim=float(Ps),
                ecart_periode=float(Ps / Pm - 1), t_amp=float(tc), amp_mes_deg=float(np.degrees(Am)), amp_sim_deg=float(np.degrees(As)),
                ecart_amp=float(As / Am - 1))


def validation_lachers():
    segs = segments_lachers()
    pub = json.load(open(os.path.join(DL, 'lachers_20261114.json')))
    p_pub = [pub['w02'], pub['b_J'], pub['C_J'], pub['ca_J'], pub['alpha_eq'], pub['ks']]
    a0 = [s['a'][0] for s in segs]; n = [len(s['a']) for s in segs]
    sim_pub = simuler_trains(p_pub, a0, n)
    res = dict(n_trains=len(segs), params_publies=dict(zip(('w02', 'b_J', 'C_J', 'ca_J', 'alpha_eq', 'ks'), p_pub)), trains=[], croisee={})
    for i, s in enumerate(segs):
        res['trains'].append(dict(fichier=s['fichier'], taille=s['taille'], t0=s['t0'], publie=erreurs_train(s, sim_pub[i])))
    # validation croisée : ajuster sur deux fichiers, prédire le troisième
    for test in ('petit', 'moyen', 'grand'):
        appr = [s for s in segs if s['taille'] != test]
        t0 = time.time(); p = ajuster(appr)
        idx = [i for i, s in enumerate(segs) if s['taille'] == test]
        sim = simuler_trains(p, [segs[i]['a'][0] for i in idx], [len(segs[i]['a']) for i in idx])
        for k, i in enumerate(idx):
            res['trains'][i]['croisee'] = erreurs_train(segs[i], sim[k])
        res['croisee'][test] = dict(params=dict(zip(('w02', 'b_J', 'C_J', 'ca_J', 'alpha_eq', 'ks'), map(float, p))),
                                    n_apprentissage=len(appr), duree_ajustement_s=round(time.time() - t0, 1))
        print('  croisée, test %s : %d trains d\'apprentissage, ω0² = %.3f (%.0f s)' % (test, len(appr), p[0], time.time() - t0), flush=True)
    # synthèse par taille
    syn = {}
    for taille in ('petit', 'moyen', 'grand'):
        T = [r for r in res['trains'] if r['taille'] == taille]
        syn[taille] = {}
        for cle in ('publie', 'croisee'):
            syn[taille][cle] = dict(n=len(T), rms_deg_med=float(np.median([r[cle]['rms_deg'] for r in T])),
                                    rms_deg_max=float(np.max([r[cle]['rms_deg'] for r in T])),
                                    rms_rel_med=float(np.median([r[cle]['rms_rel'] for r in T])),
                                    ecart_periode_med=float(np.median([abs(r[cle]['ecart_periode']) for r in T])),
                                    ecart_amp_med=float(np.median([abs(r[cle]['ecart_amp']) for r in T])),
                                    amp0_deg=[float(np.min([r[cle]['amp0_deg'] for r in T])), float(np.max([r[cle]['amp0_deg'] for r in T]))])
    res['synthese'] = syn
    # courbes à tracer : pour chaque taille, le train le plus long ; mesuré à 50 Hz, simulé (validation croisée) à 50 Hz
    courbes = {}
    for taille in ('petit', 'moyen', 'grand'):
        idx = [i for i, s in enumerate(segs) if s['taille'] == taille]
        i = max(idx, key=lambda k: len(segs[k]['a']))
        s = segs[i]
        p = [res['croisee'][taille]['params'][k] for k in ('w02', 'b_J', 'C_J', 'ca_J', 'alpha_eq', 'ks')]
        sim = simuler_trains(p, [s['a'][0]], [len(s['a'])])[0]
        k = np.arange(0, len(s['a']), 10)
        courbes[taille] = dict(fichier='donnees/pendule_lachers/%s.csv.gz' % s['fichier'], t0=s['t0'], dt=10 * DT,
                               mesure=np.round(np.degrees(s['a'][k]), 2).tolist(), simule=np.round(np.degrees(sim[k]), 2).tolist(),
                               simule_publie=np.round(np.degrees(sim_pub[i][:len(s['a'])][k]), 2).tolist(),
                               erreurs=res['trains'][i]['croisee'], erreurs_publie=res['trains'][i]['publie'])
    res['courbes'] = courbes
    return res


# ------------------------------------------------------------------ 2. prédiction en boucle ouverte sur des journaux
class Pendule:
    """Modèle du pendule identifié le 14/11 (pendule_RL/sim/pendule.py, repris tel quel) ; φ imposé (mesuré)."""
    def __init__(self):
        L = json.load(open(os.path.join(DL, 'lachers_20261114.json')))
        H = json.load(open(os.path.join(DL, 'tete_20261114.json')))
        P = json.load(open(os.path.join(DL, 'poussee_20261114.json')))
        self.w02, self.bJ, self.CJ, self.caJ = L['w02'], L['b_J'], L['C_J'], L['ca_J']
        self.eta, self.kap = H['eta'], H['kappa']
        self.tk, self.tx0, self.tc = P['k'], P['x0'], P['c']
        self.tau_m, self.t_d = P.get('tau_m', 0.035), P.get('t_d', 0.010)
        self.kp, self.mgr, self.kT = P.get('k_p'), P.get('mgr_si_banc', 2.81), 1.57e-6

    def t_ss(self, gaz, V):
        x = np.clip(gaz * V - self.tx0, 0, None)
        return self.tk * x * x + self.tc * x

    def acc(self, a, v, phi, w, ww, tt):
        om = np.sqrt(np.maximum(tt, 1e-12) * self.mgr / self.kT)
        tt = np.where(tt > 0, tt * np.maximum(0.0, 1.0 - (-A_BRAS * v * np.sin(phi)) / (self.kp * om)), tt)
        r2 = self.eta * G / (A_BRAS * self.w02)
        J = 1 - 2 * self.eta * (1 - np.cos(phi))
        K = self.kap + self.eta * np.cos(phi)
        num = (self.w02 * (-(1 - r2) * np.sin(a) - r2 * np.sin(a + phi) - A_BRAS * tt * np.sin(phi))
               - K * ww + self.eta * np.sin(phi) * (2 * v * w + w * w)
               - self.bJ * v - self.CJ * np.tanh(v / EPS) - self.caJ * v * np.abs(v))
        return num / J


def prediction_journal(fichier, horizons=(0.25, 0.5, 1.0), pas_depart=0.1, h=0.001):
    d = lire_csv(os.path.join(DP, fichier))
    t = d['t_s'] - d['t_s'][0]; al = d['alpha_rad']; ph = d['phi_rad']; gz = d['gaz']; V = d['bus_V']
    dt = float(np.median(np.diff(t)))
    # grille régulière à 100 Hz (lectures du servo), vitesses et accélérations lissées (Savitzky-Golay, 7 points, ordre 3)
    tg = np.arange(t[0], t[-1], 0.01)
    al, ph, gz, V = (np.interp(tg, t, x) for x in (al, ph, gz, V))
    va = savgol_filter(al, 7, 3, deriv=1, delta=0.01)
    vp = savgol_filter(ph, 7, 3, deriv=1, delta=0.01); ap = savgol_filter(ph, 7, 3, deriv=2, delta=0.01)
    M = Pendule()
    Hmax = max(horizons); nH = int(round(Hmax / 0.01))
    k0 = np.arange(50, len(tg) - nH - 1, int(round(pas_depart / 0.01)))
    a = al[k0].copy(); v = va[k0].copy()
    nd = int(round(M.t_d / 0.01))
    tt = M.t_ss(gz[np.maximum(k0 - nd, 0)], V[np.maximum(k0 - nd, 0)])   # poussée supposée établie au départ
    sub = int(round(0.01 / h))
    pred = {H: None for H in horizons}
    traj = np.empty((len(k0), nH + 1)); traj[:, 0] = a
    for j in range(nH):
        k = k0 + j
        tss = M.t_ss(gz[np.maximum(k - nd, 0)], V[np.maximum(k - nd, 0)])
        for s in range(sub):
            f = s / sub
            phi = ph[k] + f * (ph[k + 1] - ph[k]); w = vp[k] + f * (vp[k + 1] - vp[k]); ww = ap[k] + f * (ap[k + 1] - ap[k])
            tt = tt + (tss - tt) * (1 - np.exp(-h / M.tau_m))
            v = v + h * M.acc(a, v, phi, w, ww, tt); a = a + h * v
        traj[:, j + 1] = a
    res = dict(fichier='donnees/pendule/' + fichier, n_departs=int(len(k0)), duree_s=float(tg[-1] - tg[0]), horizons={})
    for H in horizons:
        n = int(round(H / 0.01))
        # seulement les départs où le bras bouge vraiment pendant l'horizon (excursion mesurée > 2°) : au repos (bras pendant,
        # collé ou tenu en haut immobile), toute prédiction est juste et la médiane ne dirait rien
        exc = np.array([np.ptp(al[k:k + n + 1]) for k in k0])
        m = np.degrees(exc) > 2.0
        e_mod = np.degrees(np.abs(traj[m, n] - al[k0[m] + n]))
        e_nai = np.degrees(np.abs(al[k0[m]] + va[k0[m]] * H - al[k0[m] + n]))
        e_fix = np.degrees(np.abs(al[k0[m]] - al[k0[m] + n]))
        res['horizons']['%.2f' % H] = dict(n=int(m.sum()), mediane_deg=float(np.median(e_mod)), p90_deg=float(np.percentile(e_mod, 90)),
                                           naif_mediane_deg=float(np.median(e_nai)), naif_p90_deg=float(np.percentile(e_nai, 90)),
                                           immobile_mediane_deg=float(np.median(e_fix)), excursion_mediane_deg=float(np.median(np.degrees(exc[m]))),
                                           part_meilleur=float(np.mean(e_mod < e_nai)))
    # une fenêtre de 6 s montrée : prédictions successives de 1 s (départs toutes les 0,5 s) sur la mesure
    tmid = {'20261114_215656_pol50.csv.gz': 14.0, '20261115_115045_nmpc_poussees.csv.gz': 21.0}.get(fichier, 40.0)
    i0 = int(np.searchsorted(tg, tmid)); i1 = i0 + 600
    mes = np.unwrap(al[i0:i1 + 1])
    pieces = []
    for kk, k in enumerate(k0):
        if i0 <= k < i1 - nH and (k - i0) % 50 == 0:
            pieces.append(dict(t=round(float(tg[k] - tg[i0]), 2), a=np.round(np.degrees(traj[kk, ::5]), 2).tolist()))
    res['montre'] = dict(t0=float(tg[i0]), dt=0.01, mesure=np.round(np.degrees(al[i0:i1 + 1]), 2).tolist(),
                         phi=np.round(np.degrees(ph[i0:i1 + 1]), 2).tolist(), gaz=np.round(gz[i0:i1 + 1], 3).tolist(),
                         predictions=pieces, dt_pred=0.05)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preparer', action='store_true')
    a = ap.parse_args()
    if a.preparer:
        preparer(); return
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    res = dict(date=time.strftime('%Y-%m-%d'), script='experiences/m_validation.py')
    print('lâchers…', flush=True)
    res['lachers'] = validation_lachers()
    print('prédictions sur les journaux…', flush=True)
    res['predictions'] = {}
    for cle, f, nom, vu in (('rl', '20261114_215656_pol50.csv.gz', 'politique RL au banc, 14/11 soir', False),
                            ('nmpc', '20261115_115045_nmpc_poussees.csv.gz', 'NMPC au banc, 15/11', False),
                            ('poussee', '20261114_145306_poussee_E.csv.gz', 'poussée en place, 14/11 (essai d\'identification de la poussée)', True)):
        r = prediction_journal(f)
        r.update(nom=nom, vu_identification=vu)
        res['predictions'][cle] = r
        print('  %-8s %s' % (cle, {H: round(v['mediane_deg'], 2) for H, v in r['horizons'].items()}), flush=True)
    res['duree_s'] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(OUT, 'validation.json'), 'w'), indent=1, ensure_ascii=False)
    # résumé lisible
    L = res['lachers']['synthese']
    with open(os.path.join(OUT, 'resume.md'), 'w') as fo:
        fo.write('# Validation mesuré / simulé (volet M, %s)\n\n' % res['date'])
        fo.write('## Lâchers libres du bras (%d trains)\n\n| lâcher | trains | amplitude initiale | RMS ajusté | RMS non vu (validation croisée) | RMS/amplitude non vu | écart de période non vu | écart d\'amplitude à 10 s non vu |\n|---|---|---|---|---|---|---|---|\n' % res['lachers']['n_trains'])
        for k, v in L.items():
            fo.write('| %s | %d | %.0f-%.0f° | %.2f° | %.2f° (max %.2f°) | %.1f %% | %.2f %% | %.1f %% |\n' % (
                k, v['croisee']['n'], *v['croisee']['amp0_deg'], v['publie']['rms_deg_med'], v['croisee']['rms_deg_med'], v['croisee']['rms_deg_max'],
                100 * v['croisee']['rms_rel_med'], 100 * v['croisee']['ecart_periode_med'], 100 * v['croisee']['ecart_amp_med']))
        fo.write('\n## Prédiction en boucle ouverte du bras (φ et gaz mesurés imposés ; départs où le bras bouge de plus de 2° pendant l\'horizon)\n\n| journal | départs retenus | horizon | excursion médiane | erreur médiane modèle | p90 | naïf (vitesse constante) médiane | modèle meilleur |\n|---|---|---|---|---|---|---|---|\n')
        for k, r in res['predictions'].items():
            for H, v in r['horizons'].items():
                fo.write('| %s | %d | %s s | %.1f° | %.2f° | %.2f° | %.2f° | %.0f %% |\n' % (r['nom'], v['n'], H, v['excursion_mediane_deg'], v['mediane_deg'], v['p90_deg'], v['naif_mediane_deg'], 100 * v['part_meilleur']))
    print('écrit %s (%.0f s)' % (os.path.join(OUT, 'validation.json'), time.time() - t0))


if __name__ == '__main__':
    main()
