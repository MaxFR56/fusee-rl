"""Poursuite bornée automatique : répéter l'apprentissage avec deux nouvelles graines.

Le choix de ±4° est motivé par le rejeu réel de l'équilibre, pas par les graines
réservées de validation. La plage ±1,5° reste l'ablation conservée de la vague 1.
"""
import concurrent.futures
import datetime
import json
from pathlib import Path
import subprocess
import time
import campagne as C

ROOT=Path(__file__).resolve().parent


def state(phase,**kwargs):
    d=dict(phase=phase,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**kwargs)
    p=ROOT/'etat_replications.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(p)
    print(json.dumps(d),flush=True)


def main():
    while True:
        r=subprocess.run(['systemctl','--user','is-active','tete-seule3-superviseur-v3-20261116'],capture_output=True,text=True)
        if r.stdout.strip() not in ('active','activating'):break
        state('attente_vague1');time.sleep(30)
    if not (ROOT/'TERMINE').exists():raise RuntimeError('La première vague V3 ne s’est pas terminée normalement')
    models=[('original',ROOT.parent/'sim'/'params_fideles.json'),('collecte16',ROOT.parent/'collecte_20261116'/'params_collecte.json')]
    pending=[(tag,pf,seed) for tag,pf in models for seed in (1123,1777)]
    active={};done=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        while pending or active:
            for f,name in list(active.items()):
                if f.done():f.result();done.append(name);del active[f]
            if pending and len(active)<2 and C.available()>=6.:
                tag,pf,seed=pending.pop(0)
                active[pool.submit(C.chain,tag,pf,4.,seed)]=f'{tag}_s{seed}'
            state('apprentissage_gpu',running=list(active.values()),done=done,pending=[f'{x[0]}_s{x[2]}' for x in pending])
            if pending or active:time.sleep(30)
    for tag,pf in models:
        state('validation_gpu',condition=tag)
        env=dict(C.ENV,PARAMS_FIDELES=str(pf),PLACEMENT_MAX_DEG='4.')
        C.run('validation.py',['replications_'+tag],'validation_replications_'+tag+'.log',env)
    (ROOT/'TERMINE_REPLICATIONS').write_text(datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n')
    state('termine')


if __name__=='__main__':
    try:main()
    except BaseException as e:state('erreur',erreur=str(e));raise
