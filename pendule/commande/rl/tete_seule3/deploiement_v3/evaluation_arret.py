"""Évaluation indépendante : aucune récompense/commande comptée après première perte.
Les trajectoires mortes restent calculées en batch mais toutes leurs contributions
ultérieures sont nulles. Nouvelles graines, modèle fixé par PARAMS_FIDELES.
"""
import functools,json,pickle,sys,os
from pathlib import Path
import jax
import jax.numpy as j
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'rl_superviseur_v3'))
import options as O
import reseau as R
assert jax.default_backend()=='gpu'
@functools.partial(jax.jit,static_argnames=('guide',))
def evaluer(p,seed,guide=False):
    n=1024;cfg=O.E.Config(init='bas',gaz_plafond=.65,poussee_max=0.,T_ep=1e6)
    c=O.reset(jax.random.PRNGKey(seed),n,cfg)
    def body(car,k):
        c,tot,failed,longest=car
        a=O.teacher(c) if guide else j.argmax(R.acteur(p,O.observer(c)),axis=-1)
        c,_,_,m=O.step(c,a,cfg)
        active=(k>=100)&~failed
        vals=j.stack([m['zero'],m['rest'],m['high'],m['energy'],m['command_restarts']],-1)
        tot+=j.where(active[:,None],vals,0.)
        longest=j.where(failed,longest,j.maximum(longest,c.off_age))
        return (c,tot,failed|m['failed'],longest),None
    (_,t,f,l),_=jax.lax.scan(body,(c,j.zeros((n,5)),j.zeros(n,bool),j.zeros(n)),j.arange(1200))
    return dict(zero=j.mean(t[:,0])/11000,repos=j.mean(t[:,1])/11000,haut=j.mean(t[:,2])/11000,
        energie=j.mean(t[:,3]),relances_min=j.mean(t[:,4])/110*60,echec=j.mean(f),p30=j.mean(l>=3000),max_coupure_med=j.median(l)*.01)
paths=[None]+[ROOT.parent/'rl_superviseur_v3/resultats'/name/'params_meilleur.pkl' for name in ['v3_original_b4.0','v3_original_b4.0_s1123','v3_original_b4.0_s1777']]
if os.environ.get('GUIDE_ONLY')=='1':paths=[None]
dummy=R.init_reseau(jax.random.PRNGKey(0),O.OBS_DIM,O.N_ACTIONS,cache_v=(128,128))
rows=[];dest=ROOT/('evaluation_arret_'+sys.argv[1]+'.json')
for path in paths:
    p=dummy if path is None else pickle.load(path.open('rb'))
    for seed in (61967,71967,81967):
        row=dict(policy='guide' if path is None else path.parent.name,seed=seed,metrics={k:float(v) for k,v in evaluer(p,seed,guide=path is None).items()})
        rows.append(row);tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(rows,indent=2)+'\n');tmp.replace(dest)
        print(json.dumps(row),flush=True)
