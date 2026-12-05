"""Programme ponctuel envoyé au Pi par stdin ; réutilise son swingup.py validé."""
import fcntl
import json
import os
from pathlib import Path
import serial
import statistics
import subprocess
import sys
import time

lock=open(Path.home()/'.collecte_rl.lock','w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
for entry in Path('/proc').iterdir():
    if not entry.name.isdigit():continue
    try:cmd=(entry/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
    except (OSError,PermissionError):continue
    if 'python' in cmd and 'swingup' in cmd:
        raise RuntimeError('Un swingup utilise déjà le banc : '+entry.name)

s=serial.Serial('/dev/ttyACM0',115200,timeout=.1)
rows=[];serv=0;pre=None
try:
    s.write(b's\nl1\n');t=time.monotonic()
    last_c=last_s=t
    while time.monotonic()-t<180:
        line=s.readline().decode(errors='replace').strip()
        try:
            if line.startswith('#C,'):
                c=line.split(',');rows.append((int(c[2]),float(c[4])));last_c=time.monotonic()
            elif line.startswith('#S,'):serv+=1;last_s=time.monotonic()
        except (ValueError,IndexError):pass
        now=time.monotonic()
        if now-t<4:continue
        if len(rows)<100 or serv<20 or now-last_c>.5 or now-last_s>.5:
            raise RuntimeError('Mesures codeur/servo absentes ou périmées pendant le prévol')
        r=rows[-1000:];ps=[x[0] for x in r];vs=[x[1] for x in r]
        bas=((statistics.median(ps)+1200)%2400-1200)*.15
        pre=dict(codeur=len(rows),servo=serv,bus_med=statistics.median(vs),amplitude_pas=max(ps)-min(ps),bas_deg=bas,attente_repos_s=now-t)
        if not 10.5<pre['bus_med']<13.8:
            raise RuntimeError('Bus hors plage au prévol : '+json.dumps(pre))
        if pre['amplitude_pas']<=2 and abs(bas)<5:break
    else:
        print(json.dumps(dict(prevol=pre,ok=False,cause='pas de retour au repos dans les 180 s')),flush=True);sys.exit(2)
finally:
    s.write(b's\nl0\n');s.close()

name,kind=sys.argv[1:3];duration=float(sys.argv[3])
folder=Path.home()/'superviseur_v3_20261116'
env=dict(os.environ,GAZMAX='0.65',PLAFOND='0.65',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
for k in ('BLANC','POUSSEES','POUSSEE_GAZ','CONSIGNES','SINUS','JOYSTICK','ECO','BOUCLES','POLITIQUE_SUIVI','GEL_TETE','TETE_SEULE','TETE_HYBRIDE','POLITIQUE','SUPERVISEUR','SUPERVISEUR_FIXE','SUPERVISEUR_OMBRE'):
    env.pop(k,None)
if kind=='garage2':
    script=Path.home()/'swingup.py'
    env.update(POLITIQUE='politique_final_sure.npz',TETE_SEULE='params_garage2.json',TETE_HYBRIDE='1')
else:
    script=folder/'swingup_superviseur.py'
    env['SUPERVISEUR']=str(folder/'superviseur_v3.npz')
    if kind=='fixe':env['SUPERVISEUR_FIXE']='1'
    if kind=='ombre':env.update(BLANC='1',SUPERVISEUR_OMBRE='1')
out=Path.home()/'essais'/(name+'.stdout.txt');start=time.time()
with out.open('w') as stream:
    proc=subprocess.run(['timeout','--signal=INT','--kill-after=5',str(int(duration+60)),'python3','-u',str(script),name,'15',str(duration),'1.1','999'],cwd=Path.home(),env=env,stdout=stream,stderr=subprocess.STDOUT)
files=sorted((Path.home()/'essais').glob('*_'+name+'.log'),key=lambda x:x.stat().st_mtime)
if not files:raise RuntimeError('Aucun journal créé')
log=files[-1];arrets=[];maxgaz=0;maxphi=0.;samples=[];timing=None;cuts=0;prev='';urows=0
for line in log.open(errors='replace'):
    if '#ARRET' in line:arrets.append(line.strip())
    if '#TEMPS_SUPERVISEUR ' in line:timing=json.loads(line.split('#TEMPS_SUPERVISEUR ',1)[1])
    if '#U,' in line or '#T,' in line:
        marker='#U,' if '#U,' in line else '#T,'
        phase=line.split(marker,1)[1].split(',')[0]
        if phase=='coupé' and prev!='coupé':cuts+=1
        prev=phase
        if marker=='#U,':urows+=1
    if '#L,' in line:
        try:
            t=float(line.split(' ',1)[0]);parts=line.split('#L,',1)[1].strip().split(',')
            a=float(parts[1]);g=int(parts[-1]);phi_cmd=float(parts[-2])
            maxgaz=max(maxgaz,g);maxphi=max(maxphi,abs(phi_cmd))
            if parts[0]!='attente':samples.append((t,a,g))
        except (ValueError,IndexError):pass
ok=proc.returncode==0 and not arrets and maxgaz<=650
if kind=='ombre':ok=ok and maxgaz==0 and maxphi<1e-5 and urows>500
if kind!='garage2':ok=ok and timing is not None and timing['ms_p99']<5.
result=dict(ok=ok,kind=kind,name=name,prevol=pre,returncode=proc.returncode,log=str(log),
    stdout=str(out),seconds=time.time()-start,arrets=arrets,max_gaz_permille=maxgaz,coupures=cuts,timing=timing)
steady=[x for x in samples if x[0]>=25.]
if steady:
    import math
    top=lambda a:abs((a-math.pi+math.pi)%(2*math.pi)-math.pi)<math.radians(5)
    off=[x[2]==0 and top(x[1]) for x in steady]
    run=best=0.;last=steady[0][0]-.01;starts=0;previous=False;lost=0;waslost=False
    for x,isoff in zip(steady,off):
        dt=min(max(x[0]-last,0.),.1);last=x[0]
        run=run+dt if isoff else 0.;best=max(best,run)
        if previous and not isoff:starts+=1
        previous=isoff
        bad=abs((x[1]-math.pi+math.pi)%(2*math.pi)-math.pi)>math.radians(10)
        if bad and not waslost:lost+=1
        waslost=bad
    elapsed=steady[-1][0]-steady[0][0]+.01
    result.update(frac_gaz_zero_sommet=sum(off)/len(off),plus_long_zero_s=best,
                  relances_min=starts/elapsed*60,pertes10=lost,duree_mesuree_s=elapsed)
print(json.dumps(result),flush=True)
sys.exit(0 if ok else 2)

