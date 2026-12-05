# Estimation rapide des premiers modes du bras (Euler-Bernoulli, sections lues dans Bras.FCStd),
# tête (servo, équerres, moteur, hélice) = corps rigide au bout. Ordre de grandeur seulement.
import csv, numpy as np, math
E=69000.0  # N/mm2
# sections (s depuis le pivot, mm) : A mm2, I_plan (autour de X) mm4, I_hors_plan mm4
S=[l.split() for l in open('sections.txt')]
s=np.array([float(x[0]) for x in S]); A=np.array([float(x[1]) for x in S])
Ip=np.array([float(x[2]) for x in S]); Io=np.array([float(x[3]) for x in S])
P=np.array([-29.08,-26.50,-18.35])
rows=list(csv.DictReader(open('masses.csv')))
mob=[r for r in rows if r['ensemble']=='mobile']
# axe du bras : du pivot vers le CdG de la tête (support MT30 / servo)
head_keys=('Servo_elec','TopbRAKCET','Bottom_bracket','Jonction','.Body.','Gemfan','Helice_nut','Group.','Group001.','Visse_servo','Visses_Bracket','support_MT30','Faisceau_MT30','FicheServo')
def G(r): return np.array([float(r['Gx_mm']),float(r['Gy_mm']),float(r['Gz_mm'])])
srv=[r for r in mob if 'Servo_elec' in r['chemin']][0]
u=G(srv)-P; u[0]=0; u/=np.linalg.norm(u)
X=np.array([1.,0,0]); n=np.cross(u,X)   # n : transverse dans le plan de swing
L_end=508.0
beam_items=[];head=[]
for r in mob:
    if '.bras.' in r['chemin'] or r['famille'] in ('axe du pivot',"entretoise d'axe"): continue
    d=G(r)-P; sa=d@u
    (head if sa>L_end-5 else beam_items).append((r,sa,d))
Mh=sum(float(r['masse_g']) for r,_,_ in head)/1000
Gh=sum(float(r['masse_g'])*d for r,_,d in head)/1000/Mh
def Iabout(items,axis,point):
    J=0
    for r,_,d in items:
        m=float(r['masse_g'])/1000
        I=np.array([[float(r['Ixx_G_g_mm2']),float(r['Ixy_G']),float(r['Ixz_G'])],
                    [float(r['Ixy_G']),float(r['Iyy_G_g_mm2']),float(r['Iyz_G'])],
                    [float(r['Ixz_G']),float(r['Iyz_G']),float(r['Izz_G_g_mm2'])]])*1e-9  # kg m2
        rr=(d-point)*1e-3; J+=axis@I@axis+m*(rr@rr-(rr@axis)**2)
    return J
print(f"tête : {Mh*1000:.0f} g, CdG à s = {Gh@u:.0f} mm, déport hors plan x = {Gh[0]:.1f} mm")
print("objets sur le bras :", [(r['piece'][:18],round(float(r['masse_g']),1),round(sa)) for r,sa,_ in beam_items if float(r['masse_g'])>3])
def modes(Iarr, bc, krot=None, axis=None):
    # tout en SI : m, kg, N
    ne=60; Lm=L_end/1000; xs=np.linspace(0,Lm,ne+1); le=xs[1]-xs[0]
    ndof=2*(ne+1); K=np.zeros((ndof,ndof)); M=np.zeros((ndof,ndof))
    for e in range(ne):
        xm=(xs[e]+xs[e+1])/2*1000
        EI=E*1e6*np.interp(xm,s,Iarr)*1e-12; m=2700*np.interp(xm,s,A)*1e-6
        k=EI/le**3*np.array([[12,6*le,-12,6*le],[6*le,4*le**2,-6*le,2*le**2],[-12,-6*le,12,-6*le],[6*le,2*le**2,-6*le,4*le**2]])
        mm=m*le/420*np.array([[156,22*le,54,-13*le],[22*le,4*le**2,13*le,-3*le**2],[54,13*le,156,-22*le],[-13*le,-3*le**2,-22*le,4*le**2]])
        idx=[2*e,2*e+1,2*e+2,2*e+3]; K[np.ix_(idx,idx)]+=k; M[np.ix_(idx,idx)]+=mm
    for r,sa,_ in beam_items:
        i=int(round(sa/1000/le)); i=min(max(i,0),ne); M[2*i,2*i]+=float(r['masse_g'])/1000
    e=(Gh@u-L_end)/1000; Jh=Iabout(head,axis,Gh)
    i=2*ne; M[i,i]+=Mh; M[i,i+1]+=Mh*e; M[i+1,i]+=Mh*e; M[i+1,i+1]+=Mh*e*e+Jh
    fixed=[0,1]
    if bc=='pinned': fixed=[0]
    if bc=='spring': fixed=[0]; K[1,1]+=krot
    free=[j for j in range(ndof) if j not in fixed]
    w2=np.sort(np.real(np.linalg.eigvals(np.linalg.solve(M[np.ix_(free,free)],K[np.ix_(free,free)]))))
    w2=w2[w2>1e-3]
    return np.sqrt(w2)/2/np.pi
# unités : K en N/mm ×1e3 = N/m ; M en kg ; rotations en rad avec longueurs en mm -> inerties en kg·mm²
print("\nHORS PLAN (flexion selon l'axe du pivot, 19 mm) :")
print("  encastré parfait      :", np.round(modes(Io,'clamped',axis=n)[:3],1),"Hz")
for kr in (20000,8000,4000,2000):
    print(f"  ressort {kr:5d} N·m/rad :", np.round(modes(Io,'spring',kr,axis=n)[:3],1),"Hz")
print("DANS LE PLAN (50 mm), pivot libre en rotation : 1er mode flexible")
print("  articulé-libre        :", np.round(modes(Ip,'pinned',axis=X)[:3],1),"Hz")
