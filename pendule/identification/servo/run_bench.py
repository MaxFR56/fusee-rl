#!/usr/bin/env python3
"""Lance le benchmark du servo (firmware bench_servo) et enregistre :
  - servo_<date>.csv : t_us,cible,pos,vit,charge,tension_dV,temp,courant (lu par l'ESP32)
  - alim_<date>.csv  : t,V,I,P (RD6012W, via rd_serveur)
puis trace et résume (retard, temps de montée 10-90 %, dépassement, vitesse max)."""
import json, os, socket, subprocess, sys, threading, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PORT = '/dev/ttyACM0'
ICI = Path(__file__).parent / 'resultats'
ICI.mkdir(exist_ok=True)
tag = time.strftime('%Y%m%d_%H%M%S')
f_servo, f_alim = ICI / f'servo_{tag}.csv', ICI / f'alim_{tag}.csv'
PAS_DEG = 360 / 4096


def alim(stop, t0):
    with open(f_alim, 'w') as f, socket.create_connection(('127.0.0.1', 8081), timeout=5) as s:
        f.write('t,V,I,P\n')
        fs = s.makefile('rw')
        while not stop.is_set():
            fs.write(json.dumps({'cmd': 'etat'}) + '\n'); fs.flush()
            r = json.loads(fs.readline())
            if r['ok']:
                e = r['res']; f.write(f"{time.time() - t0:.3f},{e['V']},{e['I']},{e['P']}\n")


def main():
    subprocess.run(['stty', '-F', PORT, '115200', 'raw', '-echo'], check=True)
    fd = os.open(PORT, os.O_RDWR | os.O_NOCTTY)
    time.sleep(0.3)
    os.read(fd, 65536) if False else None
    stop = threading.Event(); t0 = time.time()
    th = threading.Thread(target=alim, args=(stop, t0), daemon=True); th.start()
    os.write(fd, b'GO\n')
    buf, lignes, debut = b'', [], False
    tmax = time.time() + 60
    while time.time() < tmax:
        buf += os.read(fd, 65536)
        *ls, buf = buf.split(b'\n')
        for l in ls:
            l = l.decode(errors='replace').strip()
            if l == '#debut': debut = True; continue
            if l == '#fin': tmax = 0; break
            if l.startswith('#'): print(l); continue
            if debut and l: lignes.append(l)
    stop.set(); th.join(2); os.close(fd)
    f_servo.write_text('\n'.join(lignes) + '\n')
    analyser()


def analyser():
    d = np.genfromtxt(f_servo, delimiter=',', names=True)
    t = (d['t_us'] - d['t_us'][0]) / 1e6
    cible, pos = d['cible'] * PAS_DEG, d['pos'] * PAS_DEG
    dt = np.diff(t)
    print(f"{len(t)} échantillons, {1 / np.median(dt):.0f} Hz (médiane), tension {np.median(d['tension_dV']) / 10:.1f} V")
    res = []
    idx = np.where(np.diff(d['cible']) != 0)[0] + 1
    for k, i in enumerate(idx):
        j = idx[k + 1] if k + 1 < len(idx) else len(t)
        p0, p1 = pos[i - 1], cible[i]
        amp = p1 - p0
        if abs(amp) < 1: continue
        seg_t, seg_p = t[i:j] - t[i], pos[i:j]
        fr = (seg_p - p0) / amp
        def premier(x):
            w = np.where(fr >= x)[0]
            return seg_t[w[0]] if len(w) else np.nan
        retard, t10, t90 = premier(0.02), premier(0.1), premier(0.9)
        dep = (np.max(fr) - 1) * 100
        vmax = np.max(np.abs(np.gradient(seg_p, seg_t + 1e-9))) if len(seg_t) > 3 else np.nan
        err = abs(seg_p[-1] - p1)
        res.append((amp, retard * 1e3, (t90 - t10) * 1e3, dep, vmax, err))
    print(f"{'échelon':>8} {'retard ms':>9} {'montée ms':>9} {'dépass %':>8} {'vmax °/s':>9} {'erreur °':>8}")
    for a, r_, m, dp, v, e in res:
        print(f"{a:8.1f} {r_:9.1f} {m:9.1f} {dp:8.1f} {v:9.0f} {e:8.2f}")
    fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    ax[0].plot(t, cible, 'k--', lw=1, label='consigne'); ax[0].plot(t, pos, lw=1.2, label='position'); ax[0].set_ylabel('°'); ax[0].legend()
    ax[1].plot(t, d['vit'] * PAS_DEG, lw=1); ax[1].set_ylabel('vitesse lue °/s')
    ax[2].plot(t, d['courant'], lw=1, label='courant servo (brut)'); ax[2].set_ylabel('courant (unités servo)')
    try:
        a = np.genfromtxt(f_alim, delimiter=',', names=True)
        ax2 = ax[2].twinx(); ax2.plot(a['t'] - a['t'][0] + 0.0, a['I'], 'r', lw=1, label='RD6012W A'); ax2.set_ylabel('A (RD6012W)', color='r')
    except Exception:
        pass
    ax[2].set_xlabel('s'); fig.suptitle(f'Servo ST3025, échelons — {tag}'); fig.tight_layout()
    png = ICI / f'bench_{tag}.png'; fig.savefig(png, dpi=110)
    print('figure :', png); print('données :', f_servo, f_alim)


if __name__ == '__main__':
    main()
