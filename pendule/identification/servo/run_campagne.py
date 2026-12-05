#!/usr/bin/env python3
"""Campagne de mesures du ST3025 (firmware campagne_servo). Un CSV par essai dans resultats/campagne_<date>/,
plus alim.csv (RD6012W) et plan.txt. Arrêt immédiat si la position ne suit plus (blocage)."""
import json, os, socket, subprocess, sys, threading, time
from pathlib import Path

PORT = '/dev/ttyACM0'
tag = time.strftime('%Y%m%d_%H%M%S')
DOS = Path(__file__).parent / 'resultats' / f'campagne_{tag}'
DOS.mkdir(parents=True)

PLAN = ['ZERO']
for a in (0.5, 1, 2, 3):                       # petits échelons : régime linéaire
    for s in (1, -1):
        PLAN += [f'STEP {s * a} 400'] * 5
for a in (5, 10, 20, 45, 80):                  # échelons moyens et grands
    for s in (1, -1):
        PLAN += [f'STEP {s * a} 600'] * 3
for A in (1, 5):                               # sinus de faible / moyenne amplitude
    for f in (0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30):
        PLAN.append(f'SINE {A} {f} {max(1.0, 6 / f):.2f} 2')
for f in (0.5, 1, 2, 3, 5):                    # grande amplitude : saturations
    PLAN.append(f'SINE 20 {f} {max(1.5, 4 / f):.2f} 2')
PLAN += ['CHIRP 2 0.5 25 12 2', 'CHIRP 10 0.5 8 10 2']
PLAN += ['SINE 30 2 3 10', 'SINE 30 2 3 2']    # même sinus commandé à 100 Hz et à 500 Hz
PLAN += ['RAND 60 20 300 30 1', 'RAND 10 10 120 20 2']   # validation
PLAN += ['ZERO']


def alim(stop, t0):
    with open(DOS / 'alim.csv', 'w') as f, socket.create_connection(('127.0.0.1', 8081), timeout=5) as s:
        f.write('t,V,I,P\n'); fs = s.makefile('rw')
        while not stop.is_set():
            fs.write(json.dumps({'cmd': 'etat'}) + '\n'); fs.flush()
            r = json.loads(fs.readline())
            if r['ok']:
                e = r['res']; f.write(f"{time.time() - t0:.3f},{e['V']},{e['I']},{e['P']}\n")


def main():
    (DOS / 'plan.txt').write_text('\n'.join(PLAN) + '\n')
    subprocess.run(['stty', '-F', PORT, '921600', 'raw', '-echo'], check=True)
    fd = os.open(PORT, os.O_RDWR | os.O_NOCTTY)
    stop = threading.Event(); t0 = time.time()
    threading.Thread(target=alim, args=(stop, t0), daemon=True).start()
    buf = b''
    for n, test in enumerate(PLAN):
        os.write(fd, (test + '\n').encode())
        lignes, fini, tmax = [], False, time.time() + 60
        while not fini and time.time() < tmax:
            buf += os.read(fd, 65536)
            *ls, buf = buf.split(b'\n')
            for l in ls:
                l = l.decode(errors='replace').strip()
                if l == '#done': fini = True; break
                if l and not l.startswith('#'): lignes.append(l)
        if not fini:
            print('ARRÊT : pas de fin pour', test); break
        (DOS / f'{n:03d}_{test.replace(" ", "_")}.csv').write_text('t_us,cible,pos,vit,charge,tension_dV,temp,courant\n' + '\n'.join(lignes) + '\n')
        # contrôle de blocage : à la fin de l'essai, la position doit être revenue près du zéro
        try:
            pos = int(lignes[-1].split(',')[2]); err = abs(pos - 2088)
        except Exception:
            err = 0
        print(f'{n:3d} {test:28s} {len(lignes):6d} pts  écart final {err * 360 / 4096:5.2f}°', flush=True)
        if err > 40:
            print('ARRÊT : le servo ne revient pas au zéro'); break
    stop.set(); os.close(fd)
    print('données :', DOS)


if __name__ == '__main__':
    main()
