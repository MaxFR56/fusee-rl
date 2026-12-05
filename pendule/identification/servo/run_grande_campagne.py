#!/usr/bin/env python3
"""Grande campagne d'identification du ST3025 (firmware campagne_servo).

Traçabilité : chaque campagne a son dossier resultats/campagne_<date>/ avec
  - plan.txt (essais prévus), meta.json (conditions, calage, sources), firmware/ (copie du .ino exécuté),
  - un CSV par essai (t_us,cible,pos,vit,charge,tension_dV,temp,courant ; cible/pos en pas bruts),
  - alim.csv (RD6012W : t,V,I,P,mode), journal.log (déroulement, incidents),
et une ligne par essai dans resultats/journal_essais.csv (index de toutes les campagnes).
Sécurité : blocage (retour au zéro), température (pause >= 55 °C, arrêt >= 65 °C), statut du servo,
protection de l'alimentation. Fin : sortie 12 V coupée, copie des résultats par rsync si SAUVEGARDE est définie."""
import hashlib, json, os, random, shutil, socket, subprocess, sys, threading, time
from pathlib import Path

ICI = Path(__file__).parent
PORT = '/dev/ttyACM0'
ZERO = 2088
RD = str(ICI.parent / 'riden' / 'rd')
tag = time.strftime('%Y%m%d_%H%M%S')
DEPUIS = int(sys.argv[sys.argv.index('--depuis') + 1]) if '--depuis' in sys.argv else 0
PARENT = sys.argv[sys.argv.index('--parent') + 1] if '--parent' in sys.argv else None
DOS = ICI / 'resultats' / f'campagne_{tag}'
JOURNAL = ICI / 'resultats' / 'journal_essais.csv'
SAUVEGARDE = os.environ.get('SAUVEGARDE', '')   # destination rsync facultative (hôte:dossier/)


# ------------------------------------------------------------------ plan
def bloc_reference():
    b = []
    for a in (1, 5, 20, 60):
        b += [f'STEP {a} 500', f'STEP {-a} 500']
    b += ['SINE 5 2 3 2', 'SINE 5 8 1.5 2', 'RAND 30 20 250 10 99']
    return b


def plan():
    P = [('REF', x) for x in ['ZERO', 'INFO'] + bloc_reference()]
    amps = (0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 30, 45, 60, 80, 100)
    for a in amps:                                           # A. grille d'échelons depuis le zéro
        hold = 300 if a <= 3 else (500 if a <= 20 else 800)
        for s in (1, -1):
            P += [('A_echelons', f'STEP {s * a} {hold}')] * 5
    for d in (-90, -60, -30, 30, 60, 90):                    # B. dépendance à la position de départ
        for s in (1, -1):
            P += [('B_depart', f'STEPAT {d} {s * 10} 500')] * 3
    freqs = (0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 7, 10, 13, 16, 20, 25, 30)
    for A in (0.5, 1, 2, 5, 10, 20, 40):                     # C. sinus (grandes amplitudes : basses fréquences)
        for f in freqs:
            if A >= 20 and f > 6: continue
            P.append(('C_sinus', f'SINE {A} {f} {max(1.0, 6 / f):.2f} 2'))
    P.append(('INFO', 'INFO'))
    for A, f0, f1, T in ((1, 0.3, 30, 20), (3, 0.3, 30, 20), (10, 0.3, 12, 20), (25, 0.2, 6, 20), (50, 0.2, 3, 20)):
        P.append(('D_chirp', f'CHIRP {A} {f0} {f1} {T} 2'))  # D. chirps
    for k, (A, h0, h1) in enumerate([(5, 10, 100), (10, 10, 150), (20, 20, 250), (40, 20, 300), (60, 30, 400),
                                     (90, 50, 500), (10, 5, 40), (30, 10, 80), (60, 15, 120), (100, 100, 700)]):
        P.append(('E_aleatoire', f'RAND {A} {h0} {h1} 60 {100 + k}'))   # E. consignes aléatoires, 60 s chacune
        if k % 3 == 2: P.append(('INFO', 'INFO'))
    for dt in (20, 10, 5, 2):                                # F. cadence de commande (50 / 100 / 200 / 500 Hz)
        P += [('F_cadence', f'SINE 30 2 3 {dt}'), ('F_cadence', f'SINE 10 6 2 {dt}'), ('F_cadence', f'CHIRP 5 0.5 15 8 {dt}')]
    for a1 in (10, 30, 60):                                  # H. inversion en plein mouvement (freinage)
        for dl in (10, 20, 40, 70, 100, 150):
            for s in (1, -1):
                P.append(('H_inversion', f'REV {s * a1} {-s * a1} {dl} 600'))
    P += [('REF', x) for x in ['INFO'] + bloc_reference()]  # I. référence au milieu
    for v in (11.0, 11.5, 12.5, 12.0):                       # J. tension d'alimentation
        P.append(('J_tension', f'@V {v}'))
        P += [('J_tension', x) for x in bloc_reference()]
    P += [('REF', x) for x in ['INFO'] + bloc_reference() + ['ZERO', 'INFO']]   # référence finale
    return P


# ------------------------------------------------------------------ outils
def log(msg):
    l = f"{time.strftime('%H:%M:%S')} {msg}"
    print(l, flush=True)
    with open(DOS / 'journal.log', 'a') as f: f.write(l + '\n')


def rd(*a):
    r = subprocess.run([RD, *a], capture_output=True, text=True, timeout=15)
    return (r.stdout + r.stderr).strip()


def alim_etat():
    with socket.create_connection(('127.0.0.1', 8081), timeout=5) as s:
        s.sendall((json.dumps({'cmd': 'etat'}) + '\n').encode()); b = b''
        while not b.endswith(b'\n'): b += s.recv(4096)
    r = json.loads(b); return r['res'] if r['ok'] else None


def alim_thread(stop, t0):
    with open(DOS / 'alim.csv', 'w') as f:
        f.write('t,V,I,P,mode,sortie,protection\n')
        while not stop.is_set():
            try:
                e = alim_etat()
                if e: f.write(f"{time.time() - t0:.3f},{e['V']},{e['I']},{e['P']},{e['mode']},{int(e['sortie'])},{e['protection']}\n"); f.flush()
            except Exception as ex:
                f.write(f"{time.time() - t0:.3f},,,,erreur {ex},,\n")
            time.sleep(0.2)


class Servo:
    def __init__(self):
        subprocess.run(['stty', '-F', PORT, '921600', 'raw', '-echo'], check=True)
        self.fd = os.open(PORT, os.O_RDWR | os.O_NOCTTY); self.buf = b''

    def essai(self, cmd, tmax=120):
        os.write(self.fd, (cmd + '\n').encode())
        lignes, info, fin = [], None, time.time() + tmax
        while time.time() < fin:
            self.buf += os.read(self.fd, 65536)
            *ls, self.buf = self.buf.split(b'\n')
            for l in ls:
                l = l.decode(errors='replace').strip()
                if l == '#done': return lignes, info
                if l.startswith('#info'): info = [int(x) for x in l.split()[1:]]
                elif l and not l.startswith('#'): lignes.append(l)
        raise TimeoutError(cmd)


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


# ------------------------------------------------------------------ campagne
def main():
    DOS.mkdir(parents=True)
    P = plan()
    (DOS / 'plan.txt').write_text('\n'.join(f'{g}\t{c}' for g, c in P) + '\n')
    shutil.copytree(ICI / 'campagne_servo', DOS / 'firmware')
    shutil.copy(__file__, DOS / 'firmware' / Path(__file__).name)
    meta = dict(debut=time.strftime('%Y-%m-%d %H:%M:%S'), servo='Waveshare ST3025, ID 1, 1 Mbit/s',
                montage='banc, équerre en U seule (pas de charge), servo serré au serre-joint',
                liaison='ESP32-S3 Freenove RX=41 TX=42 -> Waveshare Bus Servo Adapter (A), cavalier A',
                alimentation='RD6012W 12,0 V (sauf bloc J), limite 1,5 A, OCP 2 A, OVP 13 V',
                calage=json.loads((ICI / 'servo_calage.json').read_text()),
                firmware_sha=sha(ICI / 'campagne_servo' / 'campagne_servo.ino'), script_sha=sha(__file__),
                unites='cible, pos en pas (360/4096 °) ; tension_dV en 0,1 V ; temp en °C ; courant, charge en unités brutes du servo',
                n_essais=len(P), reprise_de=PARENT, depuis_essai=DEPUIS)
    (DOS / 'meta.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    nouveau = not JOURNAL.exists()
    jf = open(JOURNAL, 'a')
    if nouveau: jf.write('campagne,n,groupe,essai,fichier,points,duree_s,ecart_final_deg,temp_C,tension_V,statut,remarque\n')

    log(f'campagne {tag} : {len(P)} essais' + (f' (reprise de {PARENT} à partir de l\'essai {DEPUIS})' if PARENT else ''))
    rd('tension', '12'); rd('courant', '1.5'); rd('ovp', '13'); rd('ocp', '2')
    rd('on'); time.sleep(2)
    stop = threading.Event(); t0 = time.time()
    threading.Thread(target=alim_thread, args=(stop, t0), daemon=True).start()
    S = Servo(); temp, statut, tension = None, 0, None
    arret = None
    try:
        for n, (g, c) in enumerate(P):
            if n < DEPUIS and not c.startswith('@V'): continue
            if c.startswith('@V'):
                v = float(c.split()[1]); assert 10.5 <= v <= 12.6
                log(f'tension -> {v} V : {rd("tension", str(v))[:60]}'); time.sleep(1.5); continue
            t1 = time.time()
            lignes, info = S.essai(c)
            dur = time.time() - t1
            fichier = ''
            if lignes:
                fichier = f'{n:04d}_{g}_{c.replace(" ", "_")}.csv'
                (DOS / fichier).write_text('t_us,cible,pos,vit,charge,tension_dV,temp,courant\n' + '\n'.join(lignes) + '\n')
                der = lignes[-1].split(','); temp = int(der[6]); tension = int(der[5]) / 10
                ecart = abs(int(der[2]) - int(der[1])) * 360 / 4096
            else:
                ecart = 0.0
            if info: temp, statut = info[0], info[2]
            rem = ''
            e = alim_etat()
            if e and e['protection'] != 'aucune': rem = f"protection alim {e['protection']}"
            jf.write(f'{tag},{n},{g},{c},{fichier},{len(lignes)},{dur:.1f},{ecart:.2f},{temp},{tension},{statut},{rem}\n'); jf.flush()
            log(f'{n:4d} {g:12s} {c:32s} {len(lignes):6d} pts {dur:5.1f} s écart {ecart:5.2f}° temp {temp} °C {rem}')
            if rem: arret = rem; break
            if statut: arret = f'statut servo {statut}'; break
            if ecart > 3 and lignes: arret = f'le servo ne rejoint pas sa cible ({ecart:.1f}°)'; break
            if temp and temp >= 65: arret = f'température {temp} °C'; break
            if temp and temp >= 55:
                log(f'pause : {temp} °C')
                while True:
                    time.sleep(30); _, info = S.essai('INFO')
                    if info: temp = info[0]
                    log(f'  pause, {temp} °C')
                    if temp <= 45: break
    except Exception as ex:
        arret = f'exception {ex!r}'
    finally:
        rd('tension', '12'); rd('off'); stop.set(); jf.close()
        meta['fin'] = time.strftime('%Y-%m-%d %H:%M:%S'); meta['arret'] = arret or 'aucun (plan complet)'
        (DOS / 'meta.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False))
        log(f'fin : {meta["arret"]} ; sortie 12 V coupée')
        if SAUVEGARDE:
            r = subprocess.run(['rsync', '-a', '--mkpath', '-e', 'ssh -o BatchMode=yes', str(ICI / 'resultats') + '/', SAUVEGARDE],
                               capture_output=True, text=True)
            log('sauvegarde : ' + ('ok' if r.returncode == 0 else r.stderr.strip()[:200]))


if __name__ == '__main__':
    main()
