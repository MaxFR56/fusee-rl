"""Rejeu capteurs identique JAX/numpy, modes et commandes à chaque tick."""
import json
import pickle
from pathlib import Path
import sys
import jax
import jax.numpy as jnp
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'rl_superviseur_v3'))
import options as O
import reseau as R
from superviseur_numpy import Superviseur,mlp,PHI_MAX

assert jax.default_backend()=='gpu'
p=pickle.load((ROOT.parent/'rl_superviseur_v3/resultats/v3_original_b4.0/params_meilleur.pkl').open('rb'))
cfg=O.E.Config(init='bas',gaz_plafond=.65,rando=1.,bruit=1.,poussee_max=0.,T_ep=1e6)
run=jax.jit(lambda c,act:O.step(c,act,cfg,trace=True))
maxdiff=np.zeros(2);modes=0;count=0;cut_ticks=0;actions_diff=0;max_integral=0.;worst={};max_obs=np.zeros(8);max_network=np.zeros(2);freeze_violations=0;max_actor=0.;max_gaz_ticks=0;max_estimateur=np.zeros(4);quiet_diff=0
for seed in (15,38,91):
    c=O.reset(jax.random.PRNGKey(seed),1,cfg)
    n=Superviseur(ROOT/'superviseur_v3.npz')
    n.demarrer(float(c.env.am[0]),float(c.env.pm[0]),float(c.env.u_prec[0,0]),float(c.env.u_prec[0,1]),float(c.env.va_obs[0]))
    sensors=(float(c.env.am[0]),float(c.env.pm[0]),float(c.env.va_obs[0]))
    for k in range(600):
        logits=R.acteur(p,O.observer(c));act=jnp.argmax(logits,axis=-1)
        identical=np.asarray(O.observer(c))[0]
        max_actor=max(max_actor,float(np.max(np.abs(mlp(n.actor,identical)-np.asarray(logits)[0]))))
        c_before=c
        c,_,_,m=run(c,act)
        tr=[np.asarray(x) for x in m['trace']]
        for j in range(10):
            oldmode=n.mode;old_u=n.u_prec
            source_est=np.array([float(c_before.zero_est[0]),float(c_before.thrust_est[0]),float(c_before.vel_est[0]),float(c_before.acc_est[0])]) if j==0 else tr[10][j-1,0,:]
            source_quiet=int(c_before.quiet_on[0]) if j==0 else int(tr[11][j-1,0])
            got=np.array(n.commande(*sensors));expected=tr[3][j,0]
            if n.mode==O.CUT and (got[1]!=0. or (oldmode==O.CUT and got[0]!=old_u)):freeze_violations+=1
            max_obs=np.maximum(max_obs,np.abs(n.last_base_obs-tr[8][j,0]))
            aa=np.clip(mlp(n.base,tr[8][j,0]),-1,1)
            same=np.array([float(aa[0]*PHI_MAX),float(np.clip((aa[1]+1)*.4,.02,.65))])
            source_base=tr[9][j,0].copy();source_base[1]=min(source_base[1],.65)
            max_network=np.maximum(max_network,np.abs(same-source_base))
            ie=abs(n.integral-float(tr[6][j,0]));max_integral=max(max_integral,ie)
            if abs(got[0]-expected[0])>maxdiff[0]:worst=dict(seed=seed,tick=k*10+j,integral_numpy=n.integral,integral_jax=float(tr[6][j,0]),target_numpy=n.target,target_jax=float(tr[5][j,0]),phi_numpy=float(got[0]),phi_jax=float(expected[0]))
            maxdiff=np.maximum(maxdiff,np.abs(got-expected))
            max_gaz_ticks=max(max_gaz_ticks,abs(round(float(got[1])*1000)-round(float(expected[1])*1000)))
            if n.mode!=int(tr[4][j,0]):modes+=1
            if j==0 and n.action!=int(act[0]):actions_diff+=1
            if n.mode==O.CUT:cut_ticks+=1
            max_estimateur=np.maximum(max_estimateur,np.abs(np.array([n.zero_est,n.thrust_est,n.vel_est,n.acc_est])-source_est))
            quiet_diff+=n.quiet_on!=source_quiet
            # Rejeu à commandes précédentes identiques : élimine la divergence numérique de récursion.
            n.u_prec=float(expected[0]);n.g_prec=float(expected[1])
            sensors=(float(tr[0][j,0]),float(tr[1][j,0]),float(tr[2][j,0]))
            count+=1
        if bool(c.env.arret[0]) or bool(c.env.bus_ko[0]):break
phi_limit=2*(2*np.pi/4096)  # deux pas de commande servo, protocole réel
gaz_limit=.001           # un pas de commande gaz, protocole réel
valid=bool(cut_ticks>100 and modes==0 and actions_diff==0 and freeze_violations==0 and quiet_diff==0 and max_estimateur.max()<1e-4 and max_network.max()<5e-5 and max_actor<5e-5 and maxdiff[0]<phi_limit and max_gaz_ticks<=1)
result=dict(validated=valid,protocol='sensor_and_wire_history_replay',max_estimateur=max_estimateur.tolist(),quiet_differences=quiet_diff,max_gaz_ticks=max_gaz_ticks,ticks=count,cut_ticks=cut_ticks,max_phi_error_rad=float(maxdiff[0]),max_gaz_error=float(maxdiff[1]),mode_differences=modes,action_differences=actions_diff,max_integral_error=max_integral,worst=worst,max_obs_error=max_obs.tolist(),max_network_error=max_network.tolist(),max_actor_error=max_actor,freeze_violations=freeze_violations,free_replay_phi_limit=phi_limit,free_replay_gaz_limit=gaz_limit)
(ROOT/'parite.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
assert cut_ticks>100,'Le test doit exercer la coupure'
assert modes==0 and actions_diff==0,result
assert valid,result
