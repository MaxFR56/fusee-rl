#!/usr/bin/env python3
"""Lit la ligne JSON du banc ESP32-S3 sur le port série, vérifie la politique contre numpy et enregistre la mesure
dans experiences/resultats_i/esp32_mesure.json, avec les temps du MPC recalculés au débit MESURÉ (au lieu de
l'hypothèse de 50 MFLOP/s de D/E/G).

  python esp32_bench/lire_mesure.py                 # port détecté automatiquement (/dev/ttyACM*, /dev/ttyUSB*)
  python esp32_bench/lire_mesure.py --port /dev/ttyUSB0 --attente 60
  python esp32_bench/lire_mesure.py --fichier journal.txt   # relire une ligne déjà capturée (sans carte)
Dépendance : pyserial (installée avec platformio).
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
RAC = os.path.dirname(ICI)
SORTIE = os.path.join(RAC, 'experiences', 'resultats_i', 'esp32_mesure.json')
ENTETE = os.path.join(RAC, 'resultats', 'politique_amortie48.h')
FLOP_REF = os.path.join(RAC, 'experiences', 'resultats_g', 'budget_calcul.json')
HYP_MFLOPS = 50.0


def lire_ligne(port, attente):
    import serial
    if port is None:
        ports = sorted(glob.glob('/dev/ttyACM*') + glob.glob('/dev/ttyUSB*') + glob.glob('/dev/cu.usb*'))
        if not ports:
            sys.exit('aucun port série trouvé : brancher la carte ou passer --port')
        port = ports[0]
    print('lecture de', port, '(la carte émet une mesure toutes les ≈ 30 s ; appuyer sur RST pour relancer)')
    t0 = time.time()
    with serial.Serial(port, 115200, timeout=1) as s:
        while time.time() - t0 < attente:
            l = s.readline().decode('utf-8', 'replace').strip()
            if l.startswith('{"banc"'):
                return l
            if l:
                print('  ', l[:120])
    sys.exit('pas de mesure reçue en %d s' % attente)


def politique_numpy(f):
    """MLP de resultats/politique_amortie48.h recalculé en float32 (référence de la vérification)."""
    txt = open(ENTETE).read()
    tab = {m.group(1): np.array([float(x.rstrip('f')) for x in m.group(2).split(',')], np.float32)
           for m in re.finditer(r'pol_amortie48_(\w+)\[\d+\] = \{([^}]*)\}', txt)}
    a = (np.asarray(f, np.float32) - tab['mu']) / tab['sig']
    dims = [(28, 48), (48, 48), (48, 3)]
    for i, (n_in, n_out) in enumerate(dims):
        w = tab['w%d' % i].reshape(n_out, n_in)
        a = w @ a + tab['b%d' % i]
        if i < 2:
            a = np.tanh(a)
    return a, tab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port')
    ap.add_argument('--attente', type=int, default=90)
    ap.add_argument('--fichier', help='lire la ligne JSON dans un fichier au lieu du port série')
    ap.add_argument('--sortie', default=SORTIE)
    args = ap.parse_args()
    if args.fichier:
        l = next(x for x in open(args.fichier) if x.startswith('{"banc"'))
    else:
        l = lire_ligne(args.port, args.attente)
    m = json.loads(l)

    # vérification numérique de la politique
    _, tab = politique_numpy(np.zeros(28))
    f0 = tab['mu']
    f1 = tab['mu'] + 0.5 * tab['sig'] * np.where(np.arange(28) % 2 == 1, -1.0, 1.0).astype(np.float32)
    o0, o1 = politique_numpy(f0)[0], politique_numpy(f1)[0]
    e = max(np.max(np.abs(o0 - m['verif']['sortie_mu'])), np.max(np.abs(o1 - m['verif']['sortie_mu_pm_demi_sigma'])))
    verif = dict(ecart_max=float(e), ok=bool(e < 1e-4), attendu_mu=o0.tolist(), attendu_mu_pm_demi_sigma=o1.tolist())

    # débit mesuré -> temps du MPC (FLOP comptés par XLA, experiences/resultats_g/budget_calcul.json)
    debits = {k: m[k]['mflops_med'] for k in ('gemv64', 'gemv128', 'matmul16', 'riccati_nx16_nu4_N20')}
    d_ric = debits['riccati_nx16_nu4_N20']
    mpc = {}
    if os.path.exists(FLOP_REF):
        fl = json.load(open(FLOP_REF))['budget']['flop_par_resolution']
        for k in ('N20_it6', 'N20_it2', 'N20_it1', 'N14_it1'):
            if k in fl:
                mpc[k] = dict(flop=fl[k]['flop'], ms_hypothese_50MFLOPS=fl[k]['flop'] / (HYP_MFLOPS * 1e3),
                              ms_au_debit_riccati=fl[k]['flop'] / (d_ric * 1e3),
                              ms_au_debit_gemv128=fl[k]['flop'] / (debits['gemv128'] * 1e3))
    pol = m['politique_amortie48']
    derive = dict(
        politique_med_us=pol['med_us'], politique_p99_us=pol['p99_us'],
        politique_ms_hypothese_50MFLOPS=pol['flop'] / (HYP_MFLOPS * 1e3),
        debits_mesures_MFLOPS=debits,
        facteur_hypothese_50MFLOPS=d_ric / HYP_MFLOPS,
        mpc=mpc,
        rapport_mpc_N20_it6_sur_politique=(mpc['N20_it6']['ms_au_debit_riccati'] * 1e3 / pol['med_us']) if 'N20_it6' in mpc else None,
        tient_dans_10ms_politique=pol['p99_us'] < 10000,
        tient_dans_40ms_mpc_N20_it6=(mpc['N20_it6']['ms_au_debit_riccati'] < 40) if 'N20_it6' in mpc else None,
    )
    out = dict(date=time.strftime('%Y-%m-%d %H:%M'), mesure_brute=m, verification=verif, derive=derive,
               note='FLOP/s = FLOP comptés / durée médiane (cycles CPU / fréquence). MPC : FLOP XLA de D/G divisés par '
                    'le débit mesuré sur la passe de Riccati (noyau le plus proche d\'une itération iLQR).')
    os.makedirs(os.path.dirname(os.path.abspath(args.sortie)), exist_ok=True)
    json.dump(out, open(args.sortie, 'w'), indent=1, ensure_ascii=False)
    print('carte %s, %d MHz' % (m['carte'], m['freq_mhz']))
    print('politique 48×48 : médiane %.1f µs, p99 %.1f µs (vérification %s, écart %.1e)' % (
        pol['med_us'], pol['p99_us'], 'OK' if verif['ok'] else 'ÉCHEC', e))
    print('débits (MFLOP/s) :', ', '.join('%s %.1f' % kv for kv in debits.items()))
    if 'N20_it6' in mpc:
        print('MPC N = 20, 6 itérations : %.0f ms au débit mesuré (hypothèse 50 MFLOP/s : %.0f ms)' % (
            mpc['N20_it6']['ms_au_debit_riccati'], mpc['N20_it6']['ms_hypothese_50MFLOPS']))
    print('écrit', args.sortie)


if __name__ == '__main__':
    main()
