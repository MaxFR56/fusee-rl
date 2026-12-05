"""PPO catégoriel pour le superviseur, JAX GPU ; compte les pas physiques."""
import argparse
import json
import math
import os
import pickle
from pathlib import Path
import time
os.environ.setdefault('JAX_COMPILATION_CACHE_DIR',str(Path(__file__).resolve().parent/'cache_jax'))
import jax
import jax.numpy as jnp
import numpy as np
import optax
import options as O
import reseau as R

ap=argparse.ArgumentParser()
ap.add_argument('nom');ap.add_argument('--pas',type=float,default=5e8)
ap.add_argument('--envs',type=int,default=2048);ap.add_argument('--rollout',type=int,default=32)
ap.add_argument('--chunk',type=int,default=5);ap.add_argument('--graine',type=int,default=191)
ap.add_argument('--repos_s',type=float,default=1.);ap.add_argument('--cout_relance',type=float,default=4.)
ap.add_argument('--depart');ap.add_argument('--epochs',type=int,default=4)
ap.add_argument('--entropie',type=float,default=.002)
ap.add_argument('--eval_n',type=int,default=512)
a=ap.parse_args()
assert jax.default_backend()=='gpu',jax.devices()
print('APPAREIL',jax.devices(),flush=True)
root=Path(__file__).resolve().parent;out=root/'resultats'/a.nom
out.mkdir(parents=True,exist_ok=True)
cfg=O.E.Config(init='mix',gaz_plafond=.65,poussee_max=0.,T_ep=60.,pen_bus=300.,bus_rando=1.3)
ne,ns=a.envs,a.rollout;nb=8;mb=ne*ns//nb
assert ne*ns%nb==0
per_update=ne*ns*O.N_MICRO
updates=max(1,math.ceil(a.pas/per_update))
schedule=optax.linear_schedule(1e-4,1e-5,updates*a.epochs*nb)
opt=optax.chain(optax.clip_by_global_norm(.5),optax.adam(schedule,eps=1e-5))


def logp(params,obs,acts):
    return jnp.take_along_axis(jax.nn.log_softmax(R.acteur(params,obs)),acts[...,None],-1)[...,0]


def update(runner,_):
    params,optim,c,obs,key=runner
    def sample(car,_):
        c,obs,key=car;key,ka,kr=jax.random.split(key,3)
        logits=R.acteur(params,obs)
        action=jax.random.categorical(ka,logits,axis=-1).astype(jnp.int32)
        lp=logp(params,obs,action);v=R.critique(params,obs)
        c2,r,done,m=O.step(c,action,cfg,a.repos_s,a.cout_relance)
        c2=O.auto_reset(c2,kr,done,cfg);obs2=O.observer(c2)
        return (c2,obs2,key),(obs,action,lp,v,r,done,m['zero'],m['rest'],m['restarts'],m['failed'])
    (c,obs,key),(oo,act,lp,v,r,done,zero,rest,restarts,fail)=jax.lax.scan(sample,(c,obs,key),None,length=ns)
    vf=R.critique(params,obs)
    def gae(c,x):
        adv,vnext=c;rr,vv,dd=x
        delta=rr+.999*vnext*(1-dd)-vv
        adv=delta+.999*.99*(1-dd)*adv
        return (adv,vv),adv
    _,adv=jax.lax.scan(gae,(jnp.zeros(ne),vf),(r,v,done.astype(jnp.float32)),reverse=True)
    returns=adv+v
    def loss(p,obs,act,oldlp,adv,ret):
        logits=R.acteur(p,obs);lp=logp(p,obs,act);vv=R.critique(p,obs)
        ratio=jnp.exp(lp-oldlp);adv=(adv-adv.mean())/(adv.std()+1e-8)
        actor=-jnp.minimum(ratio*adv,jnp.clip(ratio,.8,1.2)*adv).mean()
        critic=.5*((vv-ret)**2).mean()
        prob=jax.nn.softmax(logits);ent=-jnp.sum(prob*jax.nn.log_softmax(logits),-1).mean()
        return actor+.5*critic-a.entropie*ent,(actor,critic,ent)
    def epoch(car,_):
        p,optim,key=car;key,kp=jax.random.split(key)
        perm=jax.random.permutation(kp,ne*ns)
        batch=[x.reshape((ne*ns,)+x.shape[2:])[perm].reshape((nb,mb)+x.shape[2:]) for x in (oo,act,lp,adv,returns)]
        def mini(car,b):
            p,optim=car
            (_,aux),grad=jax.value_and_grad(loss,has_aux=True)(p,*b)
            change,optim=opt.update(grad,optim,p)
            return (optax.apply_updates(p,change),optim),aux
        (p,optim),aux=jax.lax.scan(mini,(p,optim),batch)
        return (p,optim,key),aux
    (params,optim,key),aux=jax.lax.scan(epoch,(params,optim,key),None,length=a.epochs)
    metrics=dict(r=r.mean(),zero=zero.mean()/O.N_MICRO,repos=rest.mean()/O.N_MICRO,
        relances_min=restarts.mean()/O.DT*60,echecs=fail.mean(),valeur=aux[1].mean(),entropie=aux[2].mean())
    return (params,optim,c,obs,key),metrics


@jax.jit
def bloc(runner):return jax.lax.scan(update,runner,None,length=a.chunk)


def save(name,value):
    p=out/name;t=p.with_suffix(p.suffix+'.tmp')
    if name.endswith('.pkl'):
        with t.open('wb') as f:pickle.dump(value,f)
    else:t.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    t.replace(p)


def selection(ev):
    return 1000*ev['repos']-5000*ev['echec']-2*ev['relances_min']-.05*ev['energie_tenue']


if __name__=='__main__':
    key=jax.random.PRNGKey(a.graine);kp,ke,key=jax.random.split(key,3)
    params=R.init_reseau(kp,O.OBS_DIM,O.N_ACTIONS,cache_v=(128,128))
    params['acteur'][-1]['b']=jnp.array([1.,-.5,-.5,1.5,-2.])
    if a.depart:params=jax.tree_util.tree_map(jnp.asarray,pickle.load(open(a.depart,'rb')))
    c=O.reset(ke,ne,cfg);runner=(params,opt.init(params),c,O.observer(c),key)
    journal=dict(args=vars(a),physics_steps_per_decision=10,architecture='V3 : imitation puis PPO, placement guidé, protocole réel',
        config_options=dict(obs_dim=O.OBS_DIM,placement_max_deg=float(np.degrees(O.TARGET_MAX)),quiet_ticks=O.QUIET_TICKS,
            active_gaz_min=O.ACTIVE_GAZ_MIN,quantification_gaz=.001,quantification_servo=float(O.E.QP),
            calibration=os.environ.get('PARAMS_FIDELES','originale')),courbe=[],evals=[])
    t0=time.time();best=-1e9
    if a.depart:
        # Le curriculum ne doit pas perdre un bon checkpoint de départ si
        # les premières mises à jour dégradent la politique.
        p=jax.device_get(runner[0])
        ev={k:float(v) for k,v in O.evaluate(p,n=a.eval_n,seed=19016).items()}
        best=selection(ev)
        save('params_meilleur.pkl',p)
        journal['evals'].append(dict(pas=0,appris=ev,source=a.depart))
        print('EVALUATION_DEPART',json.dumps(ev),flush=True)
    print('OBJECTIF',updates*per_update,'pas physiques',flush=True)
    for i in range(0,updates,a.chunk):
        runner,metrics=bloc(runner)
        m={k:float(np.asarray(v)[-1]) for k,v in metrics.items()}
        if not all(np.isfinite(v) for v in m.values()):raise RuntimeError('Métriques PPO non finies')
        steps=(i+a.chunk)*per_update
        row=dict(pas=steps,secondes=time.time()-t0,**m);journal['courbe'].append(row)
        print(json.dumps(row),flush=True)
        if (i//a.chunk)%16==15 or i+a.chunk>=updates:
            p=jax.device_get(runner[0]);ev={k:float(v) for k,v in O.evaluate(p,n=a.eval_n,seed=19016).items()}
            baseline={k:float(v) for k,v in O.evaluate(p,n=a.eval_n,seed=19016,heuristic=True).items()}
            print('EVALUATION',json.dumps(ev),'REGLE_FIXE',json.dumps(baseline),flush=True)
            journal['evals'].append(dict(pas=steps,appris=ev,regle_fixe=baseline))
            # Mesure de repos conditionnée à la tenue, coût des redémarrages
            # et de l'énergie ; échecs conservés dans le dénominateur.
            score=selection(ev)
            save('params_dernier.pkl',p);save(f'params_{steps//1000000}M.pkl',p)
            if score>best:best=score;save('params_meilleur.pkl',p)
        save('journal.json',journal)
    print('TERMINE',time.time()-t0,flush=True)
