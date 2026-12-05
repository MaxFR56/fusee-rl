"""Même mécanique, commandes arrondies au protocole réel du banc."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'sim'))
import env_fidele as _E
import jax.numpy as jnp
_original=_E.avancer

def avancer(s,cmd,cfg):
    cmd=jnp.stack([jnp.round(cmd[:,0]/_E.QP)*_E.QP,jnp.round(cmd[:,1]*1000)/1000],-1)
    return _original(s,cmd,cfg)

_E.avancer=avancer
sys.modules[__name__]=_E
