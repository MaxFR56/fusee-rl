"""Chargement des paramètres physiques (params/fusee_params.json, complété par le jeu de base
params/fusee_params_provisoire.json pour les grandeurs qu'il ne définit pas).

Format attendu : {"meta": {...}, "parametres": {nom: {"valeur": nombre | liste, "unite", "source", "plage": [min, max] | null}}}
`charger()` renvoie un dict nom -> jnp.ndarray (pytree JAX : vmap possible sur des jeux tirés au hasard).
"""
import json
import os

import jax
import jax.numpy as jnp
import numpy as np

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FICHIER_A = os.path.join(RACINE, 'params', 'fusee_params.json')
FICHIER_B = os.path.join(RACINE, 'params', 'fusee_params_provisoire.json')


def _lire(fichier):
    d = json.load(open(fichier))
    return d.get('parametres', d), d.get('meta', {})


def adapter_a(pa):
    """Adapte les noms/unités de params/fusee_params.json vers les noms du simulateur (table de correspondance).
    Ne garde que ce qui est reconnu ; le reste vient du jeu de base."""
    from .correspondance_a import convertir
    return convertir(pa)


def charger(fichier=None, verbeux=False):
    """Paramètres nominaux (dict nom -> jnp array) + plages (dict nom -> (min, max)) + description de la source."""
    pb, _ = _lire(FICHIER_B)
    vals = {k: np.asarray(v['valeur'], dtype=np.float32) for k, v in pb.items()}
    plages = {k: tuple(v['plage']) for k, v in pb.items() if v.get('plage')}
    source = 'jeu de base (params/fusee_params_provisoire.json)'
    f = fichier or (FICHIER_A if os.path.exists(FICHIER_A) else None)
    if f is not None and os.path.abspath(f) != os.path.abspath(FICHIER_B):
        pa, meta = _lire(f)
        va, pla = adapter_a(pa)
        for k, v in va.items():
            vals[k] = np.asarray(v, dtype=np.float32)
        plages.update(pla)
        source = 'paramètres CAO et banc (%s) + %d valeurs complémentaires (capteurs, vent, sol)' % (
            meta.get('version', os.path.basename(f)), len(set(vals) - set(va)))
    if verbeux:
        print('paramètres :', source)
    return {k: jnp.asarray(v) for k, v in vals.items()}, plages, source


def tirer(key, p, plages, echelle=1.0):
    """Randomisation de domaine : chaque scalaire ayant une plage est tiré uniformément dans
    [nominal + echelle (min - nominal), nominal + echelle (max - nominal)].
    Plus : CdG décalé (incertitude_cdg_xy/z), inertie x (1 ± incertitude_rel) par axe principal."""
    q = dict(p)
    noms = sorted(k for k in plages if p[k].ndim == 0)
    ks = jax.random.split(key, len(noms) + 4)
    for k, kk in zip(noms, ks[:len(noms)]):
        lo, hi = plages[k]
        lo = p[k] + echelle * (lo - p[k])
        hi = p[k] + echelle * (hi - p[k])
        q[k] = jax.random.uniform(kk, (), minval=lo, maxval=hi)
    dxy = echelle * p['incertitude_cdg_xy'] * jax.random.uniform(ks[-3], (2,), minval=-1, maxval=1)
    dz = echelle * p['incertitude_cdg_z'] * jax.random.uniform(ks[-2], (), minval=-1, maxval=1)
    q['cdg'] = p['cdg'] + jnp.array([dxy[0], dxy[1], dz])
    fi = 1.0 + echelle * 0.15 * jax.random.uniform(ks[-1], (3,), minval=-1, maxval=1)
    s = jnp.sqrt(fi)
    q['inertie_cdg'] = p['inertie_cdg'] * s[:, None] * s[None, :]
    q['cardan_decalage'] = p['cardan_decalage'] + echelle * 0.5 * p['servo_jeu'] * jax.random.uniform(ks[-4], (2,), minval=-1, maxval=1)
    return q


def tirer_n(key, p, plages, n, echelle=1.0):
    return jax.vmap(lambda k: tirer(k, p, plages, echelle))(jax.random.split(key, n))
