"""Correspondance params/fusee_params.json -> noms du simulateur.
Par défaut : les clés identiques aux noms du simulateur (mêmes unités SI) sont reprises telles quelles."""
import json
import os

import numpy as np

_B = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 'params', 'fusee_params_provisoire.json')))['parametres']


def convertir(pa):
    vals, plages = {}, {}
    for k, v in pa.items():
        if k in _B and isinstance(v, dict) and 'valeur' in v:
            if np.shape(v['valeur']) != np.shape(_B[k]['valeur']):
                continue
            vals[k] = v['valeur']
            if v.get('plage'):
                plages[k] = tuple(v['plage'])
    return vals, plages
