"""Initialisation par imitation du placement guidé, suivie séparément de PPO.

Les démonstrations sont simulées sur GPU ; l'estimateur n'utilise que les
mesures et commandes observables. Le test de classification n'est pas une
validation indépendante du contrôle.
"""
import argparse
import json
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

ap=argparse.ArgumentParser();ap.add_argument('nom');ap.add_argument('--graine',type=int,default=919)
ap.add_argument('--envs',type=int,default=512);ap.add_argument('--epochs',type=int,default=12)
a=ap.parse_args();assert jax.default_backend()=='gpu'
ROOT=Path(__file__).resolve().parent;out=ROOT/'resultats'/a.nom;out.mkdir(parents=True,exist_ok=True)
cfg=O.E.Config(init='mix',gaz_plafond=.65,poussee_max=0.,T_ep=60.)


@jax.jit
def demonstrations(key):
    ke,key=jax.random.split(key);c=O.reset(ke,a.envs,cfg)
    def body(car,_):
        c,key=car;key,kr=jax.random.split(key)
        obs=O.observer(c);action=O.teacher(c)
        c,_,done,_=O.step(c,action,cfg,rest_s=.2,restart_cost=.2)
        return (O.auto_reset(c,kr,done,cfg),key),(obs,action)
    _,data=jax.lax.scan(body,(c,key),None,length=600)
    return data


if __name__=='__main__':
    t=time.time();print('GPU',jax.devices(),'cible max degrés',float(np.degrees(O.TARGET_MAX)),flush=True)
    key=jax.random.PRNGKey(a.graine);kd,kp,key=jax.random.split(key,3)
    obs,labels=demonstrations(kd);obs=obs.reshape((-1,O.OBS_DIM));labels=labels.reshape(-1)
    params=R.init_reseau(kp,O.OBS_DIM,O.N_ACTIONS,cache_v=(128,128))
    freq=jnp.bincount(labels,length=O.N_ACTIONS)
    weights=jnp.clip(labels.size/(O.N_ACTIONS*jnp.maximum(freq,1)),.25,20.)
    print('Démonstrations',labels.size,'classes',np.asarray(freq).tolist(),flush=True)
    optim=optax.adam(3e-4);ostate=optim.init(params)
    batch=2048;nb=labels.size//batch
    @jax.jit
    def epoch(p,ostate,key):
        key,k=jax.random.split(key);perm=jax.random.permutation(k,labels.size)[:nb*batch].reshape((nb,batch))
        def body(car,idx):
            p,ostate=car
            def loss(p):
                logits=R.acteur(p,obs[idx]);lp=jax.nn.log_softmax(logits)
                ce=-jnp.take_along_axis(lp,labels[idx,None],-1)[:,0]
                return jnp.mean(ce*weights[labels[idx]])
            value,grad=jax.value_and_grad(loss)(p)
            change,ostate=optim.update(grad,ostate,p)
            return (optax.apply_updates(p,change),ostate),value
        (p,ostate),loss=jax.lax.scan(body,(p,ostate),perm)
        return p,ostate,key,loss.mean()
    for i in range(a.epochs):
        params,ostate,key,loss=epoch(params,ostate,key)
        print('Imitation',i,float(loss),flush=True)
    result={k:float(v) for k,v in O.evaluate(params,n=256,seed=19191).items()}
    baseline={k:float(v) for k,v in O.evaluate(params,n=256,seed=19191,heuristic=True).items()}
    pa=jax.device_get(params)
    with (out/'params_imitation.pkl').open('wb') as f:pickle.dump(pa,f)
    (out/'imitation.json').write_text(json.dumps(dict(args=vars(a),classes=np.asarray(freq).tolist(),
        secondes=time.time()-t,controle_appris=result,placement_guide=baseline),indent=2)+'\n')
    print('EVAL_CLONE',result,'REGLE_GUIDEE',baseline,flush=True)
