"""Déploiement isolé et campagne réelle : ombre, pilote, comparaison alternée."""
import datetime
import json
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'donnees';DATA.mkdir(exist_ok=True)
PI='<adresse du Raspberry Pi>'   # hôte SSH du Pi du pendule


def state(phase,**kw):
    d=dict(phase=phase,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw)
    p=ROOT/'etat.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(p)
    print(json.dumps(d),flush=True)


def main():
    parity=json.loads((ROOT/'parite.json').read_text())
    if not parity.get('validated',False):
        raise RuntimeError('Parité JAX/numpy non validée')
    state('installation_pi')
    subprocess.run(['ssh',PI,'mkdir -p ~/superviseur_v3_20261116'],check=True)
    files=[str(ROOT/x) for x in ('superviseur_numpy.py','superviseur_v3.npz','swingup_superviseur.py','export.json')]
    subprocess.run(['rsync','-a']+files+[PI+':superviseur_v3_20261116/'],check=True)
    state('benchmark_pi_sans_action')
    r=subprocess.run(['ssh',PI,'cd ~/superviseur_v3_20261116 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 superviseur_numpy.py superviseur_v3.npz'],capture_output=True,text=True,check=True,timeout=60)
    bench=json.loads(r.stdout.strip().splitlines()[-1]);(ROOT/'benchmark_pi.json').write_text(json.dumps(bench,indent=2)+'\n')
    if bench['ms_p99']>=5.:raise RuntimeError('Inférence Pi trop lente : '+json.dumps(bench))
    manifest=[]
    trials=[('ombre',12),('super',45),('garage2',130),('fixe',90),('super',130),('garage2',130)]
    for i,(kind,duration) in enumerate(trials,1):
        name=f'v3b16_{i:02d}_{kind}'
        if i>1:state('repos',essai=i,total=len(trials));time.sleep(35)
        state('essai',essai=i,total=len(trials),kind=kind,name=name,duration_s=duration)
        r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','ServerAliveInterval=10','-o','ServerAliveCountMax=3',PI,f'python3 - {name} {kind} {duration}'],
            input=(ROOT/'pi_essai_abc.py').read_text(),capture_output=True,text=True,timeout=duration+260)
        (ROOT/(name+'.sortie.txt')).write_text(r.stdout+'\n'+r.stderr)
        try:report=json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:report=dict(ok=False,erreur=r.stderr[-3000:],returncode=r.returncode)
        report['essai']=i;manifest.append(report)
        (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        if report.get('log'):subprocess.run(['rsync','-a',PI+':'+report['log'],str(DATA)+'/'],check=True)
        if r.returncode or not report.get('ok'):raise RuntimeError('Arrêt sur anomalie : '+json.dumps(report))
        if i==2 and report.get('pertes10',0):raise RuntimeError('Perte de tenue au pilote : comparaison suspendue pour analyse')
        state('rapatrie',essai=i,total=len(trials),result=report)
    (ROOT/'TERMINE').write_text(datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n')
    state('termine',essais=len(trials))


if __name__=='__main__':
    try:main()
    except BaseException as e:state('erreur',erreur=str(e));raise
