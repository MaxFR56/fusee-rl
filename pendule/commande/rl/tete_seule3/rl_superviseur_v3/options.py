"""Superviseur discret à 10 Hz, boucle physique/contrôleur à 100 Hz.

Actions : 0 maintenir le placement, 1/2 décaler sa cible de ±0,15°,
3 couper et figer (si admissible), 4 récupérer. En coupure, 0–3 maintiennent
strictement la commande de tête figée ; seule la récupération rallume.
La détection mesurée de départ impose aussi une récupération.
"""
import functools
import os
import pickle
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
import env_jax as E
import reseau as R
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)

PREP, CUT, RECOVER = 0, 1, 2
N_MICRO=10
DT=E.TS*N_MICRO
OFFSETS=jnp.array([0,1,2,4,8,16,32,64])
OBS_DIM=78
TARGET_MAX=np.radians(float(os.environ.get("PLACEMENT_MAX_DEG","4")))
QUIET_TICKS=int(os.environ.get("MIN_QUIET_TICKS","20"))
CONF_TICKS=int(os.environ.get("MIN_QUIET_CONF","50"))
ACTIVE_GAZ_MIN=.02
N_ACTIONS=5
BASE_PATH=PENDULE_RL + '/rl_fidele/m/resultats/f3/params_meilleur.pkl'
BASE=jax.tree_util.tree_map(jnp.asarray,pickle.load(open(BASE_PATH,'rb')))
NOM={k:jnp.float32(v) for k,v in E.params_nominaux().items()}


class State(NamedTuple):
    env: object
    hist: object
    mode: object
    target: object
    frozen: object
    anchor: object
    mode_age: object
    off_age: object
    still: object
    previous_am: object
    previous_pm: object
    head_v: object
    integral: object
    last_cut: object
    thrust_est: object
    zero_est: object
    quiet_on: object
    vel_est: object
    acc_est: object


def from_env(s):
    n=s.k.shape[0];z=jnp.zeros(n);zi=jnp.zeros(n,jnp.int32)
    return State(s,jnp.repeat(E.observer(s)[:,None,:],65,axis=1),
        jnp.full((n,),RECOVER,jnp.int32),z,s.u_prec[:,0],s.am,zi,zi,zi,s.am,s.pm,z,z,z,z,z,zi,z,z)


def reset(key,n,cfg):
    return from_env(E.reset(key,n,cfg))


def eligible(c):
    s=c.env
    return ((c.mode==PREP)&(c.mode_age>=20)&(s.k>=600)&
        (jnp.abs(E.wrap(s.am-jnp.pi))<np.radians(4.5))&
        (jnp.abs(s.va_obs)<.08)&(jnp.abs(c.head_v)<.3)&
        (jnp.abs(s.u_prec[:,0])>np.radians(60))&(c.still>=QUIET_TICKS)&(c.quiet_on>=CONF_TICKS)&
        (jnp.abs(E.wrap(s.am-jnp.pi)-c.zero_est)<np.radians(.35)))


def observer(c):
    extra=jnp.stack([c.target/.03,jnp.minimum(c.mode_age*E.TS/5,1),
        jnp.minimum(c.off_age*E.TS/10,1),jnp.minimum(c.still*E.TS,1),
        jnp.clip(c.head_v/5,-1,1),jnp.clip(E.wrap(c.env.am-c.anchor)/.005,-5,5),
        jnp.minimum(c.last_cut/30,1),eligible(c).astype(jnp.float32)],-1)
    return jnp.concatenate([c.hist[:,OFFSETS,:].reshape((-1,64)),
        jax.nn.one_hot(c.mode,3),extra,
        jnp.stack([c.zero_est/.05,(E.wrap(c.env.am-jnp.pi)-c.zero_est)/.05,jnp.minimum(c.quiet_on/100.,1.)],-1)],-1)


def _base_observation(c):
    s=c.env
    target=jnp.where(c.mode==PREP,c.target,0.)
    a=s.am-target
    o=E.observer(s).at[:,0].set(jnp.cos(a)).at[:,1].set(jnp.sin(a))
    o=o.at[:,7].set(c.integral/.05)
    return o


def _base_command(c):
    return E.action_vers_commande(R.acteur(BASE,_base_observation(c)))


def step(c,action,cfg,rest_s=1.,restart_cost=4.,trace=False):
    """Un choix tenu pendant 100 ms ; retour sans reset automatique."""
    z=jnp.zeros(c.mode.shape);zb=jnp.zeros(c.mode.shape,bool)
    shift=jnp.where(action==1,np.radians(.15),jnp.where(action==2,-np.radians(.15),0.))
    target=jnp.where(c.mode==PREP,jnp.clip(c.target+shift,-TARGET_MAX,TARGET_MAX),c.target)
    cut=(action==3)&eligible(c)
    restart=(action==4)&(c.mode==CUT)
    recover=(action==4)&(c.mode!=RECOVER)
    mode=jnp.where(recover,RECOVER,jnp.where(cut,CUT,c.mode))
    changed=mode!=c.mode
    c=c._replace(mode=mode,target=target,frozen=jnp.where(cut,c.env.u_prec[:,0],c.frozen),
        anchor=jnp.where(cut,c.env.am,c.anchor),mode_age=jnp.where(changed,0,c.mode_age),
        last_cut=jnp.where(restart,c.off_age*E.TS,c.last_cut))

    def micro(car,_):
        c,r,metrics,failed=car;s=c.env
        moved=jnp.abs(E.wrap(s.am-c.anchor))>=2*E.QA-1e-6
        bad=(jnp.abs(E.wrap(s.am-jnp.pi))>np.radians(5.5))|(jnp.abs(s.va_obs)>.3)
        forced=(c.mode!=RECOVER)&(bad|((c.mode==CUT)&moved))
        restart=(c.mode==CUT)&forced
        ready=((c.mode==RECOVER)&(c.mode_age>=100)&(s.k>=600)&
            (jnp.abs(E.wrap(s.am-jnp.pi))<np.radians(4.5))&(jnp.abs(s.va_obs)<.1))
        mode=jnp.where(forced,RECOVER,jnp.where(ready,PREP,c.mode))
        c=c._replace(mode=mode,mode_age=jnp.where(forced|ready,0,c.mode_age),
            target=jnp.where(forced|ready,0.,c.target),
            last_cut=jnp.where(restart,c.off_age*E.TS,c.last_cut))
        target=jnp.where(mode==PREP,c.target,0.)
        err=E.wrap(s.am-jnp.pi-target)
        integ=jnp.where(jnp.abs(err)<E.ZONE_INTEG,jnp.clip(c.integral+err*E.TS,-E.INTEG_MAX,E.INTEG_MAX),0.)
        c=c._replace(integral=integ)
        cmd=_base_command(c)
        cmd=cmd.at[:,1].set(jnp.maximum(cmd[:,1],ACTIVE_GAZ_MIN))
        bobs=_base_observation(c) if trace else None
        bcmd=cmd if trace else None
        cmd=jnp.where((mode==CUT)[:,None],jnp.stack([c.frozen,z],-1),cmd)
        cmd=cmd.at[:,1].set(jnp.clip(cmd[:,1],0.,.65))
        cmd=jnp.where(failed[:,None],jnp.stack([c.frozen,z],-1),cmd)
        s2,cmd=E.avancer(s,cmd,cfg)
        ep,_=E.energie_pas(s,s2)
        angle=jnp.abs(E.wrap(s2.x[0]-jnp.pi))
        high=(angle<np.radians(5))&~s2.arret&~s2.bus_ko
        new_failed=s2.arret|s2.bus_ko|((s2.k>=600)&(angle>np.radians(10)))
        first_failed=new_failed&~failed
        failed=failed|new_failed
        off=(mode==CUT)&(cmd[:,1]<=1e-6)&high&~failed
        off_age=jnp.where(off,c.off_age+1,0)
        rest=off&(off_age>=int(round(rest_s/E.TS)))&(s2.x[4]<1e-4)
        r+=E.TS*(2.*high+8.*rest)-.1*ep-restart_cost*restart-100.*first_failed
        still=jnp.where(s2.am==c.previous_am,c.still+1,0)
        hv=.5*c.head_v+.5*(s2.pm-c.previous_pm)/E.TS
        # Estimation utilisable au banc, sans paramètres vrais de l'épisode.
        # Deux pas de retard de gaz + dynamique nominale du moteur.
        g_delay=c.hist[:,1,5]*E.GAZ_MAX
        tsteady=E.t_ss(NOM,g_delay,NOM['V0'])
        thrust=c.thrust_est+(tsteady-c.thrust_est)*(1-jnp.exp(-E.TS/NOM['tau_m']))
        vel=c.vel_est+.1*(s2.va_obs-c.vel_est)
        acc=c.acc_est+.1*((vel-c.vel_est)/E.TS-c.acc_est)
        dl=E.wrap(s2.am-jnp.pi)
        zero_now=dl-E.A*thrust*jnp.sin(s2.pm)-(acc+NOM['bJ']*vel+NOM['CJ']*jnp.tanh(vel/NOM['eps']))/NOM['w02']
        quiet=(mode!=CUT)&(jnp.abs(hv)<.15)&(jnp.abs(s2.pm)>np.radians(60))&(jnp.abs(s2.va_obs)<.1)&(jnp.abs(dl)<np.radians(6))
        quiet_on=jnp.where(mode==CUT,c.quiet_on,jnp.where(quiet,c.quiet_on+1,0))
        zero_now=jnp.clip(zero_now,-np.radians(6),np.radians(6))
        zero_est=jnp.where(quiet,jnp.where(c.quiet_on==0,zero_now,c.zero_est+.02*(zero_now-c.zero_est)),c.zero_est)
        hist=jnp.concatenate([E.observer(s2)[:,None,:],c.hist[:,:-1,:]],axis=1)
        c=c._replace(env=s2,hist=hist,mode_age=c.mode_age+1,off_age=off_age,still=still,
            previous_am=s2.am,previous_pm=s2.pm,head_v=hv,thrust_est=thrust,zero_est=zero_est,quiet_on=quiet_on,vel_est=vel,acc_est=acc)
        command_restart=(s.u_prec[:,1]<=0.)&(cmd[:,1]>0.)
        metrics=metrics+jnp.stack([off,rest,high,restart,ep,first_failed,command_restart],-1)
        tr=(s2.am,s2.pm,s2.va_obs,cmd,c.mode,c.target,c.integral,c.off_age,bobs,bcmd,jnp.stack([zero_est,thrust,vel,acc],-1),quiet_on) if trace else None
        return (c,r,metrics,failed),tr

    init_metrics=jnp.stack([z,z,z,restart.astype(jnp.float32),z,z,z],-1)
    (c,r,m,failed),tr=jax.lax.scan(micro,(c,-restart_cost*restart,init_metrics,zb),None,length=N_MICRO)
    done=failed|(c.env.k>=int(round(cfg.T_ep/E.TS)))
    return c,r,done,dict(zero=m[:,0],rest=m[:,1],high=m[:,2],restarts=m[:,3],energy=m[:,4],failed=failed,command_restarts=m[:,6],trace=tr)


def auto_reset(c,key,done,cfg):
    fresh=reset(key,c.mode.shape[0],cfg)
    n=done.shape[0]
    return jax.tree_util.tree_map(lambda x,y:jnp.where(done.reshape((-1,)+(1,)*(x.ndim-1)),y,x)
        if x.ndim>=1 and x.shape[0]==n else x,c,fresh)


def teacher(c):
    # Déplacement progressif de la cible vers l'équilibre estimé, puis gel.
    eq=jnp.clip(c.zero_est,-TARGET_MAX,TARGET_MAX)
    step=np.radians(.075)
    placement=jnp.where(eq<c.target-step,2,jnp.where(eq>c.target+step,1,0))
    placement=jnp.where(c.quiet_on>=CONF_TICKS,placement,0)
    return jnp.where(c.mode==CUT,3,jnp.where(c.mode==RECOVER,0,jnp.where(eligible(c),3,placement))).astype(jnp.int32)


@functools.partial(jax.jit,static_argnames=('n','seed','seconds','heuristic'))
def evaluate(params,n=512,seed=19016,seconds=120,heuristic=False):
    cfg=E.Config(init='bas',gaz_plafond=.65,poussee_max=0.,T_ep=1e6)
    c=reset(jax.random.PRNGKey(seed),n,cfg);z=jnp.zeros(n)
    def body(car,k):
        c,tot,failed,longest=car
        action=teacher(c) if heuristic else jnp.argmax(R.acteur(params,observer(c)),axis=-1)
        c,_,_,m=step(c,action,cfg)
        failed=failed|m['failed']
        active=k>=100
        vals=jnp.stack([m['zero'],m['rest'],m['high'],m['restarts'],m['energy'],m['command_restarts']],-1)
        tot+=jnp.where(active,vals,0.)
        return (c,tot,failed,jnp.maximum(longest,c.off_age)),None
    (_,tot,fail,longest),_=jax.lax.scan(body,(c,jnp.zeros((n,6)),jnp.zeros(n,bool),z),jnp.arange(int(seconds/DT)))
    duration=seconds-10
    return dict(zero=jnp.mean(tot[:,0])/(duration*100),repos=jnp.mean(tot[:,1])/(duration*100),
        haut=jnp.mean(tot[:,2])/(duration*100),relances_min=jnp.mean(tot[:,5])/duration*60,
        recuperations_min=jnp.mean(tot[:,3])/duration*60,
        energie_tenue=jnp.mean(tot[:,4]),echec=jnp.mean(fail),p30=jnp.mean(longest>=3000),
        max_coupure_med=jnp.median(longest)*E.TS)
