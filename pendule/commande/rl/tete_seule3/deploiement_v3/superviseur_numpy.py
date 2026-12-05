"""Superviseur PPO numpy à 100 Hz (choix à 10 Hz), sans dépendance JAX.

Même calendrier que rl_superviseur_v3/options.py. command() reçoit la mesure du
tick courant ; l'état post-mesure du tick précédent est reconstruit au début.
Les deux intégrales (observation f3 et placement) restent distinctes.
"""
import math
import time
import numpy as np

TS=.01
PHI_MAX=math.radians(80)
QA=2*math.pi/2400
OFFSETS=np.array([0,1,2,4,8,16,32,64])
PREP,CUT,RECOVER=0,1,2


def wrap(x):
    return float((np.float32(x)+np.float32(math.pi))%np.float32(2*math.pi)-np.float32(math.pi))


def delta(a,target=0.):
    return wrap(np.float32(np.float32(a)-np.float32(math.pi)-np.float32(target)))


def mlp(layers,x):
    for w,b in layers[:-1]:x=np.tanh(x@w+b)
    return x@layers[-1][0]+layers[-1][1]


class Superviseur:
    def __init__(self,path,fixe=False):
        with np.load(path,allow_pickle=False) as z:
            self.actor=[(z[f'actor_w{i}'],z[f'actor_b{i}']) for i in range(int(z['actor_n']))]
            self.base=[(z[f'base_w{i}'],z[f'base_b{i}']) for i in range(int(z['base_n']))]
            self.nom={k[4:]:np.float32(z[k]) for k in z.files if k.startswith('nom_')}
            self.target_max=float(z['target_max']);self.quiet_ticks=int(z['quiet_ticks'])
        self.fixe=fixe;self.actif=False
        self.timings=[]

    def demarrer(self,a,phi,u_prec=0.,gaz_prec=0.,va=0.):
        self.k=0;self.mode=RECOVER;self.target=0.;self.frozen=float(u_prec);self.anchor=float(a)
        self.mode_age=0;self.off_age=0;self.still=0
        self.previous_am=float(a);self.previous_pm=float(phi);self.head_v=0.
        self.integral=0.;self.base_integral=0.;self.last_cut=0.
        self.u_prec=float(u_prec);self.g_prec=float(gaz_prec);self.n_imp=0;self.pending=False
        self.a=float(a);self.phi=float(phi);self.va=float(va)
        self.hist=np.repeat(self.base_obs()[None,:],65,axis=0)
        self.thrust_est=np.float32(0);self.zero_est=np.float32(0);self.quiet_on=0;self.vel_est=np.float32(0);self.acc_est=np.float32(0)
        self.actif=True;self.action=3;self.failed_macro=False

    def base_obs(self):
        return np.array([math.cos(self.a),math.sin(self.a),self.va/5,self.phi/PHI_MAX,
            self.u_prec/PHI_MAX,self.g_prec/.8,0.,self.base_integral/.05],np.float32)

    def eligible(self):
        return (self.mode==PREP and self.mode_age>=20 and self.k>=600 and
            abs(delta(self.a))<math.radians(4.5) and abs(self.va)<.08 and
            abs(self.head_v)<.3 and abs(self.u_prec)>math.radians(60) and self.still>=self.quiet_ticks and self.quiet_on>=50 and
            abs(delta(self.a)-self.zero_est)<math.radians(.35))

    def observation(self):
        extra=np.array([self.target/.03,min(self.mode_age*TS/5,1),min(self.off_age*TS/10,1),
            min(self.still*TS,1),np.clip(self.head_v/5,-1,1),np.clip(wrap(self.a-self.anchor)/.005,-5,5),
            min(self.last_cut/30,1),float(self.eligible())],np.float32)
        one=np.zeros(3,np.float32);one[self.mode]=1
        return np.concatenate([self.hist[OFFSETS].reshape(64),one,extra,
            np.array([self.zero_est/.05,(delta(self.a)-self.zero_est)/.05,min(self.quiet_on/100,1)],np.float32)])

    def commande(self,a,phi,va):
        begin=time.perf_counter()
        self.a=float(a);self.phi=float(phi);self.va=float(va)
        if self.pending:
            err=delta(self.a)
            self.base_integral=float(np.float32(np.clip(np.float32(self.base_integral)+np.float32(err)*np.float32(TS),-.1,.1))) if abs(err)<math.radians(20) else 0.
            self.still=self.still+1 if self.a==self.previous_am else 0
            self.head_v=.5*self.head_v+.5*(self.phi-self.previous_pm)/TS
            good=abs(err)<math.radians(5)
            if self.k>=600 and abs(err)>math.radians(10):self.failed_macro=True
            self.off_age=self.off_age+1 if self.mode==CUT and self.g_prec<=1e-6 and good and not self.failed_macro else 0
            p=self.nom;f=np.float32
            gd=f(self.hist[1,5]*f(.8));x=f(max(f(gd*p['V0']-p['tx0']),0))
            steady=f(p['sT']*(p['tk']*x*x+p['tc']*x))
            self.thrust_est=f(self.thrust_est+f(steady-self.thrust_est)*f(1-np.exp(f(-TS)/p['tau_m'])))
            vel=f(self.vel_est+f(.1)*f(f(self.va)-self.vel_est))
            acc=f(self.acc_est+f(.1)*f(f(f(vel-self.vel_est)/f(TS))-self.acc_est))
            zn=f(f(delta(self.a))-f(.5434)*self.thrust_est*f(np.sin(f(self.phi)))-(acc+p['bJ']*vel+p['CJ']*f(np.tanh(vel/p['eps'])))/p['w02'])
            quiet=self.mode!=CUT and abs(self.head_v)<.15 and abs(self.phi)>math.radians(60) and abs(self.va)<.1 and abs(delta(self.a))<math.radians(6)
            if quiet:
                zn=f(np.clip(zn,-math.radians(6),math.radians(6)))
                self.zero_est=zn if self.quiet_on==0 else f(self.zero_est+f(.02)*f(zn-self.zero_est))
            if self.mode!=CUT:self.quiet_on=self.quiet_on+1 if quiet else 0
            self.vel_est=vel;self.acc_est=acc
            self.hist[1:]=self.hist[:-1].copy();self.hist[0]=self.base_obs()
        if self.k%10==0:
            self.failed_macro=False
            if self.fixe:
                eq=np.clip(self.zero_est,-self.target_max,self.target_max)
                placement=(2 if eq<self.target-math.radians(.075) else (1 if eq>self.target+math.radians(.075) else 0)) if self.quiet_on>=50 else 0
                self.action=3 if self.mode==CUT else (0 if self.mode==RECOVER else (3 if self.eligible() else placement))
            else:self.action=int(np.argmax(mlp(self.actor,self.observation())))
            if self.mode==PREP:
                shift=math.radians(.15) if self.action==1 else (-math.radians(.15) if self.action==2 else 0.)
                self.target=float(np.float32(np.clip(np.float32(self.target)+np.float32(shift),-np.float32(self.target_max),np.float32(self.target_max))))
            cut=self.action==3 and self.eligible()
            restart=self.action==4 and self.mode==CUT
            recover=self.action==4 and self.mode!=RECOVER
            new=RECOVER if recover else (CUT if cut else self.mode)
            if new!=self.mode:self.mode_age=0
            if cut:self.frozen=self.u_prec;self.anchor=self.a
            if restart:self.last_cut=self.off_age*TS;self.n_imp+=1
            self.mode=new
        moved=abs(wrap(self.a-self.anchor))>=2*QA-1e-6
        bad=abs(delta(self.a))>math.radians(5.5) or abs(self.va)>.3
        forced=self.mode!=RECOVER and (bad or (self.mode==CUT and moved))
        ready=(self.mode==RECOVER and self.mode_age>=100 and self.k>=600 and
            abs(delta(self.a))<math.radians(4.5) and abs(self.va)<.1)
        if forced or ready:
            if forced and self.mode==CUT:self.last_cut=self.off_age*TS;self.n_imp+=1
            self.mode=RECOVER if forced else PREP;self.mode_age=0;self.target=0.
        target=self.target if self.mode==PREP else 0.
        err=delta(self.a,target)
        self.integral=float(np.float32(np.clip(np.float32(self.integral)+np.float32(err)*np.float32(TS),-.1,.1))) if abs(err)<math.radians(20) else 0.
        shifted=float(np.float32(np.float32(self.a)-np.float32(target)))
        o=self.base_obs();o[0]=math.cos(shifted);o[1]=math.sin(shifted);o[7]=self.integral/.05
        self.last_base_obs=o.copy()
        act=np.clip(mlp(self.base,o),-1,1)
        u=float(act[0]*PHI_MAX);g=float(np.clip((act[1]+1)*.4,.02,.65))
        if self.mode==CUT:u=self.frozen;g=0.
        if self.failed_macro:u=self.frozen;g=0.
        if not np.isfinite([u,g]).all():raise RuntimeError('Commande non finie')
        qp=np.float32(2*math.pi/4096)
        u=float(np.float32(np.round(np.float32(u)/qp)*qp));g=float(np.float32(np.round(np.float32(g)*1000)/1000))
        self.u_prec=u;self.g_prec=g;self.previous_am=self.a;self.previous_pm=self.phi
        self.mode_age+=1;self.k+=1;self.pending=True
        self.timings.append(time.perf_counter()-begin)
        return u,g

    @property
    def phase(self):return ('gaz','coupé','relance')[self.mode]

    def journal(self):
        return '%s,%.6f,%.6f,%.6f,%.6f,%.3f,%d,%d,%.6f,%d,%.6f'%(self.phase,delta(self.a),self.va,
            self.target,self.head_v,self.off_age*TS,self.n_imp,self.action,self.zero_est,self.quiet_on,self.thrust_est)


if __name__=='__main__':
    import json,sys
    c=Superviseur(sys.argv[1]);c.demarrer(math.pi,-PHI_MAX)
    for _ in range(10000):c.commande(math.pi,-PHI_MAX,0.)
    ms=np.array(c.timings[100:])*1000
    print(json.dumps(dict(n=len(ms),ms_mean=float(ms.mean()),ms_p99=float(np.percentile(ms,99)),ms_max=float(ms.max()))),flush=True)
