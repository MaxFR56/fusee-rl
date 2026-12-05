#!/usr/bin/env python3
"""Séparabilité des frottements (lâchers libres du 14/11) : ajustement avec un terme supprimé à la fois + corrélations. 15/11."""
import sys, numpy as np
import os
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)
sys.argv=['x']; sys.path.insert(0,'.')
import ident_lachers as L
from scipy.optimize import least_squares
D=PENDULE_RL + '/banc/essais/donnees/'
fs=[D+'20261114_115938_lacher_petit.log',D+'20261114_121035_lacher_moyen.log',D+'20261114_122105_lacher_grand.log']
segs=[]
for f in fs:
    t,a=L.charger(f)
    for i,j in L.trains(t,a):
        if any(f.endswith(n) and t1<=t[i]<=t2 for n,t1,t2 in L.EXCLURE): continue
        if np.max(np.abs(np.diff(a[i:j])))>0.5: continue
        segs.append(a[i:j])
print(len(segs))
def fit(fixe):
    # p = w02,bv,gc,ka,aeq ; fixe: dict index->value
    libres=[k for k in range(5) if k not in fixe]
    def full(q):
        p=[0]*5
        for k,v in fixe.items(): p[k]=v
        for k,v in zip(libres,q): p[k]=v
        return p+[0.0]
    def res(q):
        p=full(q); return np.concatenate([(L.simuler(p,s[0],len(s))-s)/np.sqrt(len(s))/max(abs(s[0]),0.05) for s in segs])
    p0=[22.8,0.1,0.15,0.005,0.0]; lo=[5,0,0,0,-0.05]; hi=[60,5,5,1,0.05]
    sol=least_squares(res,[p0[k] for k in libres],bounds=([lo[k] for k in libres],[hi[k] for k in libres]),x_scale=[[10,0.1,0.1,0.01,0.01][k] for k in libres])
    p=full(sol.x); e=[np.degrees(np.sqrt(np.mean((L.simuler(p,s[0],len(s))-s)**2))) for s in segs]
    J=sol.jac; 
    return p, np.median(e), np.mean(e), sol, libres
for nom,fixe in [("tout libre",{}),("sans visqueux b'=0",{1:0.0}),("sans sec C'=0",{2:0.0}),("sans traînée c_a'=0",{3:0.0})]:
    p,med,moy,sol,lib=fit(fixe)
    print(f"{nom:22s} w02={p[0]:.3f} b'={p[1]:.4f} C'={p[2]:.4f} ca'={p[3]:.5f}  rms méd {med:.2f}° moy {moy:.2f}°")
    if not fixe:
        J=sol.jac; cov=np.linalg.inv(J.T@J); sd=np.sqrt(np.diag(cov)); corr=cov/np.outer(sd,sd)
        print("  corrélations (w02,b',C',ca',deq):"); print(np.round(corr,2))
