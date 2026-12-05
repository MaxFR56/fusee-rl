import json
import pickle
from pathlib import Path
import sys
import jax
import options as O
import reseau as R

assert jax.default_backend()=='gpu'
ROOT=Path(__file__).resolve().parent
paths=sorted((ROOT/'resultats').glob('v3_*/params_meilleur.pkl'))
dummy=R.init_reseau(jax.random.PRNGKey(0),O.OBS_DIM,O.N_ACTIONS,cache_v=(128,128))
rows=[]
for path in [None]+paths:
    params=dummy if path is None else pickle.load(path.open('rb'))
    for seed in (29191,39191,49191):
        result={k:float(v) for k,v in O.evaluate(params,n=1024,seed=seed,heuristic=path is None).items()}
        rows.append(dict(policy='placement_guide' if path is None else str(path),seed=seed,condition=sys.argv[1],metrics=result))
        p=ROOT/('validation_'+sys.argv[1]+'.json');t=p.with_suffix('.tmp');t.write_text(json.dumps(rows,indent=2)+'\n');t.replace(p)
        print(json.dumps(rows[-1]),flush=True)
summary=[]
for name in sorted(set(r['policy'] for r in rows)):
    rr=[r['metrics'] for r in rows if r['policy']==name]
    summary.append(dict(policy=name,metrics={k:sum(r[k] for r in rr)/len(rr) for k in rr[0]}))
(ROOT/('bilan_'+sys.argv[1]+'.json')).write_text(json.dumps(summary,indent=2)+'\n')
