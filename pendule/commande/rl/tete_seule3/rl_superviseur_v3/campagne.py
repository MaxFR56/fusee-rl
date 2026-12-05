"""V3 : ablation de l'amplitude de placement, protocole réel, imitation+PPO."""
import concurrent.futures
import datetime
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parent
PY='python3'
ENV=dict(os.environ,XLA_PYTHON_CLIENT_PREALLOCATE='false',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4')
(ROOT/'logs').mkdir(exist_ok=True)


def state(**kw):
    d=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw)
    p=ROOT/'etat.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(p)
    print(json.dumps(d),flush=True)


def run(script,args,log,env):
    with (ROOT/'logs'/log).open('w') as f:
        subprocess.run([PY,'-u',str(ROOT/script)]+args,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)


def chain(tag,pf,bound,seed=919):
    name=f'v3_{tag}_b{bound}'+(f'_s{seed}' if seed!=919 else '')
    env=dict(ENV,PARAMS_FIDELES=str(pf),PLACEMENT_MAX_DEG=str(bound),MIN_QUIET_TICKS='20')
    run('preentrainer.py',[name+'_imitation','--graine',str(seed)],name+'_imitation.log',env)
    start=ROOT/'resultats'/(name+'_imitation')/'params_imitation.pkl'
    for suffix,steps,rest,cost,ent in [('_exploration','25e7','.2','.2','.02'),('','75e7','1.','1.','.01')]:
        nm=name+suffix
        run('train.py',[nm,'--envs','8192','--graine',str(seed),'--pas',steps,'--depart',str(start),
            '--repos_s',rest,'--cout_relance',cost,'--entropie',ent],nm+'.log',env)
        start=ROOT/'resultats'/nm/'params_meilleur.pkl'
    return name


def available():
    for l in Path('/proc/meminfo').read_text().splitlines():
        if l.startswith('MemAvailable:'):return int(l.split()[1])/1024**2
    return 0.


def main():
    state(phase='verification_gpu')
    run('verifier.py',[],'verification.log',ENV)
    run('train.py',['verification','--envs','128','--pas','204800','--rollout','16','--chunk','1','--epochs','1','--eval_n','64'],'verification_ppo.log',ENV)
    (ROOT/'VERIFICATION_OK').write_text(datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n')
    models=[('original',ROOT.parent/'sim'/'params_fideles.json'),('collecte16',ROOT.parent/'collecte_20261116'/'params_collecte.json')]
    pending=[(tag,pf,bound) for tag,pf in models for bound in (1.5,4.)]
    active={};done=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        while pending or active:
            for fut,name in list(active.items()):
                if fut.done():fut.result();done.append(name);del active[fut]
            if pending and len(active)<2 and available()>=6.:
                tag,pf,bound=pending.pop(0);name=f'{tag}_b{bound}'
                active[pool.submit(chain,tag,pf,bound)]=name
            state(phase='apprentissage_gpu',running=list(active.values()),done=done,pending=[f'{x[0]}_b{x[2]}' for x in pending])
            if pending or active:time.sleep(30)
    for tag,pf in models:
        for bound in (1.5,4.):
            name=f'{tag}_b{bound}'
            state(phase='validation_gpu',condition=name)
            run('validation.py',[name],'validation_'+name+'.log',dict(ENV,PARAMS_FIDELES=str(pf),PLACEMENT_MAX_DEG=str(bound)))
    (ROOT/'TERMINE').write_text(datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n')
    state(phase='termine')


if __name__=='__main__':
    try:main()
    except BaseException as e:state(phase='erreur',erreur=str(e));raise
