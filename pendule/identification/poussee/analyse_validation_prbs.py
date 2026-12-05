#!/usr/bin/env python3
"""Replay measured fast command sequences through the empirical thrust model."""
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.interpolate import LinearNDInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(__file__).parent; RES=BASE/'resultats'
SORTIES=Path('sorties')
SUMMARY=SORTIES/'donnees/modele-dynamique-cage-P2d-2026-10-26.csv'
FILES=sorted(p for p in RES.glob('20261026_*_dynamique_prbs_*.csv') if not p.stem.endswith('_simulation'))
# Relative change of P2d static thrust from the un-caged 12 V fit (measured 24/10).
DELTA_U=np.array([20,25,30,35,40,45,50,55,60,65,70,75,80],float)
DELTA=np.array([-.001,.005,.006,.003,.009,0,-.005,-.012,-.009,-.020,-.030,-.033,-.024])

def read_summary():
    rows=list(csv.DictReader(SUMMARY.open()))
    interp={}
    for rising,key in ((True,'up'),(False,'down')):
        q=[r for r in rows if (int(r['u1_pct'])>int(r['u0_pct']))==rising]
        pts=np.array([[float(r['u0_pct']),float(r['u1_pct'])] for r in q])
        interp[key]=(LinearNDInterpolator(pts,[float(r['td_mean_ms'])/1000 for r in q]),
                     LinearNDInterpolator(pts,[float(r['tau_mean_ms'])/1000 for r in q]))
    return interp
INTERP=read_summary()

def params(a,b):
    key='up' if b>a else 'down'
    td_i,tau_i=INTERP[key]
    td=float(td_i(a,b));tau=float(tau_i(a,b))
    if not np.isfinite(td) or not np.isfinite(tau):
        raise ValueError(f'Pas de paramètres interpolés pour {a:g}→{b:g} %')
    return td,tau

def thrust_static(u_frac,volts):
    delta=float(np.interp(u_frac*100,DELTA_U,DELTA,left=0,right=DELTA[-1]))
    return (6.19*u_frac*volts+4.31*(u_frac*volts)**2)*(1+delta)

def read_file(path):
    with path.open() as f: rows=list(csv.DictReader(f))
    t=np.array([float(r['t_esp_s']) for r in rows]); pm=np.array([int(r['gaz_pm']) for r in rows])
    y=np.array([float(r['g']) for r in rows]); v=np.array([float(r['vbus_moy']) for r in rows])
    vmax=np.array([float(r['vbus_max']) for r in rows])
    return t,pm/10.0,y,v,vmax # gas in percent

def trim_rampdown(path,t,u,y,v,vmax):
    # Ignore the intentionally ramped return to zero: it is a different input
    # law and its 2.5-point increments are outside the step-parameter table.
    du=np.abs(np.diff(u))
    bad=np.where((du>0)&(~np.isclose(du/10,np.round(du/10))))[0]
    if len(bad):
        i=int(bad[0])+1
        return t[:i],u[:i],y[:i],v[:i],vmax[:i]
    return t,u,y,v,vmax

def replay(t,u_pct,y,v):
    out=np.empty(len(t));out[0]=float(y[0])
    prev=float(u_pct[0]);s=1e6;td=tau=0.;target=thrust_static(prev/100,v[0])
    for i in range(1,len(t)):
        dt=float(t[i]-t[i-1]); cur=float(u_pct[i])
        if cur!=prev:
            td,tau=params(prev,cur); s=0.0;prev=cur
            target=thrust_static(cur/100,v[i])
            out[i]=out[i-1]
            continue
        left=max(0.,dt-max(0.,td-s))
        if left>0 and tau>0:
            out[i]=target+(out[i-1]-target)*np.exp(-left/tau)
        else: out[i]=out[i-1]
        s+=dt
    return out

all_res=[];summaries=[]
for path in FILES:
    t,u,y,v,vmax=read_file(path)
    t,u,y,v,vmax=trim_rampdown(path,t,u,y,v,vmax)
    if len(t)<100: continue
    sim=replay(t,u,y,v);err=sim-y
    summaries.append((path.name,len(t),float(np.sqrt(np.mean(err**2))),float(np.mean(err)),float(np.quantile(np.abs(err),.95)),float(np.max(vmax))))
    stride=max(1,len(t)//3000)
    with (RES/(path.stem+'_simulation.csv')).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['t_esp_s','gaz_pct','poussee_mesuree_g','poussee_simulee_g','erreur_g','vbus_moy_V','vbus_max_V'])
        w.writerows(zip(t[::stride],u[::stride],y[::stride],sim[::stride],err[::stride],v[::stride],vmax[::stride]))
    all_res.extend(err[::stride])

if not summaries: raise RuntimeError('Aucun fichier PRBS trouvé')
fig,axs=plt.subplots(2,2,figsize=(14,8),sharey=False)
for ax,(name,n,rmse,bias,maxerr,vmax),path in zip(axs.flat,summaries,FILES):
    t,u,y,v,vmax_rows=read_file(path);t,u,y,v,vmax_rows=trim_rampdown(path,t,u,y,v,vmax_rows);sim=replay(t,u,y,v);tt=t-t[0]
    stride=max(1,len(t)//4000)
    ax.plot(tt[::stride],y[::stride],color='0.55',lw=.7,label='mesure')
    ax.plot(tt[::stride],sim[::stride],color='#d1495b',lw=1.4,label='simulation')
    ax.set_title(f'{path.stem.split("_prbs_")[-1]}: RMSE={rmse:.1f} g, biais={bias:+.1f} g, bus max={vmax:.2f} V')
    ax.set_xlabel('Temps (s)');ax.set_ylabel('Poussée (g)');ax.grid(alpha=.25)
    gas=ax.twinx();gas.step(tt[::stride],u[::stride],where='post',color='#4472a8',lw=.7,alpha=.35)
    gas.set_ylim(0,80);gas.set_ylabel('Gaz (%)',color='#4472a8');gas.tick_params(axis='y',colors='#4472a8')
axs[0,0].legend(loc='upper left',fontsize=8)
fig.suptitle('Validation hors ajustement : commandes pseudo-aléatoires et modèle commande→poussée')
fig.tight_layout();fig.savefig(SORTIES/'figures/moteur-validation-sequence-commande-modele-v1.png',dpi=150)
with (RES/'validation_prbs_resume.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['fichier','n','rmse_g','biais_g','erreur_abs_p95_g','vbus_max_V']);w.writerows(summaries)
print('Fichiers:',len(summaries),'échantillons:',sum(x[1] for x in summaries),
      'RMSE global:',float(np.sqrt(np.mean(np.square(all_res)))),'g',
      'biais:',float(np.mean(all_res)),'g','P95_abs:',float(np.quantile(np.abs(all_res),.95)),'g')
for x in summaries: print(f'{x[0]} n={x[1]} RMSE={x[2]:.2f} g biais={x[3]:+.2f} g P95_abs={x[4]:.1f} g bus_max={x[5]:.2f} V')
