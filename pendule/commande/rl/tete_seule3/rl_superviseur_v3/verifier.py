"""Vérification GPU des garanties des options avant PPO."""
import jax
import jax.numpy as jnp
import numpy as np
import options as O

assert jax.default_backend()=='gpu'
E=O.E;n=8
cfg=E.Config(init='bas',rando=0.,bruit=0.,gaz_plafond=.65,T_ep=60.)
s=E.reset(jax.random.PRNGKey(8),n,cfg)
phi=jnp.full((n,),-np.round(E.PHI_MAX/E.QP)*E.QP);z=jnp.zeros(n);a=jnp.full((n,),jnp.pi)
p=dict(s.p);p['CS']=jnp.full((n,),100.)
s=s._replace(x=(a,z,phi,z,z),am=a,pm=phi,p=p,gz=z,
    u_prec=jnp.stack([phi,z],-1),hphi=jnp.repeat(phi[:,None],4,axis=1),hgaz=jnp.zeros((n,4)),k=jnp.full((n,),1000,jnp.int32))
c=O.from_env(s)._replace(mode=jnp.full((n,),O.CUT,jnp.int32),off_age=jnp.full((n,),200,jnp.int32))
assert O.observer(c).shape==(n,O.OBS_DIM)
# Modifier l'état caché vrai ne modifie pas l'observation du superviseur.
hidden=s._replace(x=(a+.01,z,phi,z,z))
np.testing.assert_array_equal(O.observer(c),O.observer(c._replace(env=hidden)))
f=jax.jit(lambda c,act:O.step(c,act,cfg))
for act in range(4):
    c2,r,done,m=f(c,jnp.full((n,),act,jnp.int32))
    np.testing.assert_array_equal(c2.mode,O.CUT)
    np.testing.assert_allclose(c2.env.u_prec[:,0],phi,atol=1e-6)
    np.testing.assert_array_equal(c2.env.u_prec[:,1],0.)
    np.testing.assert_array_equal(m['restarts'],0.)
c2,r,done,m=f(c,jnp.full((n,),4,jnp.int32))
np.testing.assert_array_equal(c2.mode,O.RECOVER)
np.testing.assert_array_equal(m['restarts'],1.)
np.testing.assert_array_less(np.asarray(c2.env.u_prec[:,1]),.650001)
# Le déplacement mesuré déclenche la récupération même si l'acteur demande de rester.
bad=c._replace(env=s._replace(am=s.am+3*E.QA))
c3,_,_,m=f(bad,jnp.full((n,),3,jnp.int32))
np.testing.assert_array_equal(c3.mode,O.RECOVER)
np.testing.assert_array_equal(m['restarts'],1.)
fresh=O.auto_reset(c,jax.random.PRNGKey(18),jnp.ones(n,bool),cfg)
np.testing.assert_array_equal(fresh.off_age,0)
np.testing.assert_array_equal(fresh.mode,O.RECOVER)
print('OK V3 GPU : observation sans état physique caché, tête/gaz figés, récupération volontaire et imposée, plafond 65 %, purge des compteurs.',flush=True)
