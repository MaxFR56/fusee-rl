"""Bilan descriptif, essais exploratoires non assimilés à une preuve statistique."""
import json,math,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent
rows=json.loads((ROOT/'manifest.json').read_text())
for r in rows:
    if r['kind']=='ombre':continue
    path=ROOT/'donnees'/Path(r.get('log','')).name
    us=[];ll=[]
    if path.is_file():
        for line in path.open(errors='replace'):
            if '#L,' in line:
                try:
                    t=float(line.split(' ',1)[0]);v=line.split('#L,',1)[1].strip().split(',')
                    if t>=25 and v[0]!='attente':ll.append((t,float(v[1]),int(v[-1])))
                except (ValueError,IndexError):pass
            if '#U,' not in line:continue
            try:
                t=float(line.split(' ',1)[0]);p=line.split('#U,',1)[1].split(',')
                if t<25 or len(p)<11:continue
                us.append((p[0],*[float(x) for x in p[1:]]))
            except ValueError:continue
    if ll:
        r['relances_commande_min']=sum(a[2]==0 and b[2]>0 for a,b in zip(ll,ll[1:]))/r['duree_mesuree_s']*60
        last=ll[-1];d=(last[1]-math.pi+math.pi)%(2*math.pi)-math.pi
        r['coupure_finale_censuree']=last[2]==0 and abs(d)<math.radians(5)
    if us:
        eligible=[u for u in us if u[0]!='coupé' and u[9]>=50]
        r['diagnostic_estimateur']=dict(n=len(us),fraction_calme=sum(u[9]>=50 for u in us)/len(us),
            zero_est_med_deg=math.degrees(statistics.median(u[8] for u in us)),
            cible_med_deg=math.degrees(statistics.median(u[3] for u in us)),
            ecart_estimateur_med_deg=math.degrees(statistics.median(abs(u[1]-u[8]) for u in us)),
            n_eligible_calme=len(eligible),fraction_dans_035_deg_si_calme=(sum(abs(u[1]-u[8])<math.radians(.35) for u in eligible)/len(eligible) if eligible else None))
summary={}
for kind in ('garage2','fixe','super'):
    rr=[r for r in rows if r['kind']==kind and r.get('ok') and r.get('duree_mesuree_s',0)>0]
    if not rr:continue
    duration=sum(r['duree_mesuree_s'] for r in rr)
    summary[kind]=dict(n=len(rr),duration_s=duration,frac_gaz_zero_sommet=sum(r['frac_gaz_zero_sommet']*r['duree_mesuree_s'] for r in rr)/duration,
        plus_long_zero_s=max(r['plus_long_zero_s'] for r in rr),pertes10=sum(r.get('pertes10',0) for r in rr))
report=dict(complete=(ROOT/'TERMINE').exists(),summary=summary,trials=rows,
    limites='Petite série exploratoire ; pilote plus court. Gaz nul au sommet = commande nulle et écart <5°, pas une mesure de poussée résiduelle nulle. Estimateur dépend du modèle nominal.')
(ROOT/'bilan.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(summary,ensure_ascii=False),flush=True)
