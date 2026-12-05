"""Export sans pickle côté Pi, acteur superviseur + politique basse f3."""
import hashlib
import json
import pickle
from pathlib import Path
import numpy as np
import os
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)

ROOT=Path(__file__).resolve().parent
source=ROOT.parent/'rl_superviseur_v3/resultats/v3_original_b4.0/params_meilleur.pkl'
base=Path(PENDULE_RL + '/rl_fidele/m/resultats/f3/params_meilleur.pkl')
actors={'actor':pickle.load(source.open('rb'))['acteur'],'base':pickle.load(base.open('rb'))['acteur']}
import sys
sys.path.insert(0,str(ROOT.parent/'rl_superviseur_v3'))
import options as O
data={'nom_'+k:np.asarray(v) for k,v in O.NOM.items()}
data['target_max']=np.float32(O.TARGET_MAX)
data['quiet_ticks']=np.int32(O.QUIET_TICKS)
for name,layers in actors.items():
    data[name+'_n']=np.int32(len(layers))
    for i,c in enumerate(layers):
        data[f'{name}_w{i}']=np.asarray(c['w'],np.float32);data[f'{name}_b{i}']=np.asarray(c['b'],np.float32)
dest=ROOT/'superviseur_v3.npz';np.savez(dest,**data)
metadata=dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    export_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),obs_dim=78,periode_s=.01,decision_s=.1,gaz_max=.65)
(ROOT/'export.json').write_text(json.dumps(metadata,indent=2)+'\n')
print(json.dumps(metadata),flush=True)
