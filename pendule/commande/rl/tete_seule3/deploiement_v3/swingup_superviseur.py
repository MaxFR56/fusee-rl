#!/usr/bin/env python3
"""Swing-up par pompage à énergie régulée + LQR au sommet, en boucle fermée sur le Pi — 14/11/2026.

Même loi que sim/commande.py (SwingUpCapture) et mêmes réglages que la simulation validée (40/40 en Monte-Carlo) :
  pompage gaz GP, φ = −φmax·sign(α̇·(E_ref − E)) ; bascule LQR (gaz G0) si |α−π| < SEUIL et |α̇| < VMAX ;
  retour au pompage si |α−π| > 30° ; une fois tenu TENUE s : gaz 0, tête au centre, fin.
  python3 swingup.py NOM [ATTENTE_s] [DUREE_MAX_s] [E_REF] [TENUE_s]
Mesures : α (#C, 500 Hz), α̇ par différence sur 10 ms + filtre 15 ms ; φ et φ̇ du servo (#S, 100 Hz, vitesse du registre).
Surveillance : bras > 900 °/s, bus hors 10-13,8 V sous gaz -> arrêt. Journal $BANC_DIR/essais/… + #L (t, mode, α, α̇, φ, φ̇, E, φ_cmd, gaz).
Le bras doit pendre immobile au lancement (référence du bas).
"""
import json, math, os, sys, time
import serial
BANC_DIR = os.path.expanduser(os.environ.get("BANC_DIR", "~"))   # dossier de travail sur le Pi du banc (tables, journaux)

nom = sys.argv[1]
ATT = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
DMAX = float(sys.argv[3]) if len(sys.argv) > 3 else 40.0
EREF = float(sys.argv[4]) if len(sys.argv) > 4 else 1.10
TENUE = float(sys.argv[5]) if len(sys.argv) > 5 else 10.0
PHI0, W02 = 2113, 23.11
BLANC = os.environ.get("BLANC") == "1"
GEL_TETE = os.environ.get("GEL_TETE") == "1"        # 15/11 : à la fin, gaz 0 mais tête laissée où elle est
GAZ_PLAFOND = int(1000 * float(os.environ.get("PLAFOND", "0.65")))   # au-delà, la LRS-100-12 décroche en régime     # essai à blanc : gaz toujours 0
# poussées logicielles (14/11) : POUSSEES="80,120,160" (ms) : pendant la tenue, tête forcée à ±80° (signe alterné) pendant
# la durée donnée, 5 s après chaque rattrapage ; le bras corrige ou retombe, repompe et revient. TENUE ignorée si POUSSEES.
PG_POUSSEE = int(os.environ.get("POUSSEE_GAZ", "0"))
POUSSEES = [float(x) for x in os.environ.get("POUSSEES", "").split(",") if x]
# consignes d'angle (14/11) : CONSIGNES="0,10,20,30,0,-10,-20,-30,0" (°, écart au sommet), 5 s chacune, 3 s après le 1er rattrapage ;
# table d'équilibres + LQR (sim/params/table_consignes.json), rampe 20 °/s, correction intégrale du gaz (k 0,8), gaz ≤ 80 %.
CONSIGNES = [float(x) for x in os.environ.get("CONSIGNES", "").split(",") if x]
# suivi sinusoïdal (14/11) : SINUS="amp_deg,freq_hz,duree_s" (au lieu de CONSIGNES), avec anticipation (vitesse et accélération de consigne)
SINUS = [float(x) for x in os.environ.get("SINUS", "").split(",") if x]
# joystick (14/11) : JOYSTICK=1 : après le swing-up, le joystick gauche (X) donne l'angle de consigne (±30°, table des équilibres),
# A = retour au sommet, B = fin (gaz 0). Manette perdue = fin. Durée maxi DUREE_MAX.
JOY = os.environ.get("JOYSTICK") == "1"
joy_dev = None; joy_x = 0.0; joy_norm = None
if JOY:
    import evdev
    from evdev import ecodes as EC
    for pth in evdev.list_devices():
        dv = evdev.InputDevice(pth)
        caps = [c[0] if isinstance(c, tuple) else c for c in dv.capabilities().get(EC.EV_ABS, [])]
        if ("xbox" in dv.name.lower() or "microsoft" in dv.name.lower()) and EC.ABS_X in caps:
            joy_dev = dv; break
    if joy_dev is None: sys.exit("JOYSTICK=1 : manette introuvable (bouton Xbox pour la reconnecter)")
    info = joy_dev.absinfo(EC.ABS_X); joy_mid, joy_half = (info.min + info.max) / 2, (info.max - info.min) / 2
    os.set_blocking(joy_dev.fd, False)
    if not CONSIGNES and not SINUS: CONSIGNES = [0.0]
    if not TAB: TAB = json.load(open(os.path.join(BANC_DIR, "table_consignes.json")))
# loi économe (15/11, étude énergie) : ECO="G_p,win°,phi_p°,E_ref,G_idle,G_h,seuil°,vmax,dE,G_eco[,t_desc,v_desc]"
#   pompage par impulsions G_p seulement à |α| < win (près du bas), gaz G_idle sinon ; régulation d'énergie avec bande morte dE ;
#   rattrapage à G_h puis descente du gaz à v_desc /s (déf. 0,05) jusqu'à G_eco, t_desc s (déf. 2) après la bascule ; gains LQR interpolés (table_K_gaz.json)
ECO = [float(x) for x in os.environ.get("ECO", "").split(",") if x]
if ECO:
    if len(ECO) == 10: ECO += [2.0, 0.05]
    GP_E, WIN_E, PHP_E, EREF, GID_E, G0H_E, SEUIL_E, VMAX, DE_E, GECO_E, TDESC_E, VDESC_E = ECO
    WIN_E, PHP_E, SEUIL = math.radians(WIN_E), math.radians(PHP_E), math.radians(SEUIL_E)
    TK = json.load(open(os.path.join(BANC_DIR, "table_K_gaz.json")))
    def k_de_gaz(g):
        G_, K_ = TK["G"], TK["K"]; j = max(0, min(len(G_) - 2, next((i for i in range(len(G_)) if G_[i] > g), len(G_) - 1) - 1))
        x = max(0.0, min(1.0, (g - G_[j]) / (G_[j + 1] - G_[j]))); return [(1 - x) * K_[j][i] + x * K_[j + 1][i] for i in range(3)]
# politique RL (15/11) : POLITIQUE=fichier.npz [GAZMAX=0.80] : la politique (rl_jax / rl_energie, politique_numpy.py) commande
#   tête et gaz dans tous les modes (montée, tenue, rattrapage) ; bascule/sortie/tenue comptées comme d'habitude
POL = None
if os.environ.get("POLITIQUE"):
    from politique_numpy import Politique
    POL = Politique(os.path.expanduser(os.environ["POLITIQUE"]), gaz_max=float(os.environ.get("GAZMAX", "0.65")))
# suivi avec aperçu (15/11, rl_suivi) : POLITIQUE_SUIVI=fichier.npz + SINUS="amp,f,durée" ou CONSIGNES="…" (5 s chacune)
POLS = None
if os.environ.get("POLITIQUE_SUIVI"):
    from politique_numpy_suivi import Politique as PolSuivi, Programme
    POLS = PolSuivi(os.path.expanduser(os.environ["POLITIQUE_SUIVI"]), gaz_max=float(os.environ.get("GAZMAX", "0.65")))
    _S = [float(x) for x in os.environ.get("SINUS", "").split(",") if x]
    _C = [float(x) for x in os.environ.get("CONSIGNES", "").split(",") if x]
    if _S:
        PROG = Programme(lambda t: math.radians(_S[0]) * math.sin(2 * math.pi * _S[1] * t) if 0 <= t < _S[2] else 0.0, 200); DUREE_PROG = _S[2]
    else:
        PROG = Programme(lambda t: math.radians(_C[min(int(t // 5), len(_C) - 1)]) if t >= 0 else 0.0, 20); DUREE_PROG = 5 * len(_C)
# tête seule moteur coupé (15/11, tete_seule) : TETE_SEULE=<chemin>/params_garage.json [TETE_HYBRIDE=1] [TETE_APRES=4]
SUP = None
if os.environ.get("SUPERVISEUR"):
    from superviseur_numpy import Superviseur
    SUP = Superviseur(os.path.expanduser(os.environ["SUPERVISEUR"]), fixe=os.environ.get("SUPERVISEUR_FIXE") == "1")
CG = None
if os.environ.get("TETE_SEULE"):
    if "garage2" in os.environ["TETE_SEULE"]:
        from controleur_garage2 import ControleurGarage2 as ControleurGarage   # tete_seule2 (LQR, modèle recalé)
    else:
        from controleur_garage import ControleurGarage
    CG = ControleurGarage(os.path.expanduser(os.environ["TETE_SEULE"]), hybride=os.environ.get("TETE_HYBRIDE") == "1")
    T_APRES = float(os.environ.get("TETE_APRES", "4"))
# boucles (14/11) : BOUCLES="E,durée_s" : tours complets à énergie E (pas de rattrapage) pendant la durée, puis E_ref et rattrapage
BOUCLES = [float(x) for x in os.environ.get("BOUCLES", "").split(",") if x]
if SINUS and not CONSIGNES: CONSIGNES = [0.0]
TAB = json.load(open(os.path.join(BANC_DIR, "table_consignes.json"))) if CONSIGNES else []
def tss(g, V=11.4):                                   # T/mgr en place (sim/params/poussee_20261114.json)
    x = max(0.0, g * V - 0.845); return 0.991 * (0.01516 * x * x + 0.05746 * x)
GP, G0, PHM, SEUIL, VMAX, SORTIE = 450, 550, math.radians(80), math.radians(20), 4.0, math.radians(30)
# handicaps / réglages (14/11) : GPOMPE, GLQR (‰), PHMAX (°, borne la tête partout), SEUIL (°), VMAX (rad/s), KLQR="k0,k1,k2,k3,k4"
GP = int(os.environ.get("GPOMPE", GP)); G0 = int(os.environ.get("GLQR", G0))
PHM = math.radians(float(os.environ.get("PHMAX", 80))); SEUIL = math.radians(float(os.environ.get("SEUIL", 20))); VMAX = float(os.environ.get("VMAX", VMAX))
if ECO: SEUIL, VMAX = math.radians(ECO[6]), ECO[7]           # la loi ECO garde son seuil et sa vitesse de rattrapage
K = [-5.817, -1.108, -0.016, -0.028, 0.057]          # sim/params/K_lqr_G55.npy (z = δα, α̇, φ, φ̇, u_{k-1})
if os.environ.get("KLQR"): K = [float(x) for x in os.environ["KLQR"].split(",")]
KBIAIS = float(os.environ.get("KBIAIS", "0"))      # 14/11 : intégrale du biais (tête nulle en moyenne) ; 0,1 validé en simulation
if os.environ.get("KPHI", "0") == "0":               # 14/11 : par défaut sans retour de φ ni φ̇ (registre bruité → oscillation de la tête à 16 Hz) ; KPHI=1 pour les remettre
    K[2] = K[3] = 0.0
PAS, PASS = 2 * math.pi / 2400, 2 * math.pi / 4096
TS, KF = 0.01, 0.01 / (0.01 + 0.015)

os.makedirs(os.path.join(BANC_DIR, "essais"), exist_ok=True)
fichier = os.path.join(BANC_DIR, time.strftime(f"essais/%Y%m%d_%H%M%S_{nom}.log"))
s = serial.Serial("/dev/ttyACM0", 115200, timeout=0)
time.sleep(0.2); s.reset_input_buffer()
def env(c): s.write((c + "\n").encode())
env("l1"); env("s"); env(f"v{PHI0}")
t0 = time.time(); tampon = b""; n = 0
pas0 = None; a = 0.0; a_prec = None; v = 0.0; phi = 0.0; w = 0.0; vb = 12.0
mode = "attente"; biais = 0.0; dref_p = 0.0; vref_p = 0.0; aref_f = 0.0; dref = 0.0; dgaz = 0.0; t_c0 = None; ip = 0; t_pousse = None; sg_p = 1.0; u_prec = 0.0; phic = 0.0; gaz = 0; t_tenu = None; t_dec = 0.0; arret = None; hist = []; t_c = 0.0; t_s = 0.0; t_l1 = 0.0; n_bas = 0; reset_fait = False
with open(fichier, "w") as f:
    f.write(f"# swingup E_ref {EREF} GP {GP} G0 {G0} seuil {math.degrees(SEUIL):.0f} vmax {VMAX} phmax {math.degrees(PHM):.0f} K {K} tenue {TENUE} attente {ATT}\n")
    print(f"moteur dans {ATT:.0f} s ; bras pendu immobile")
    if SUP: f.write("#U phase,delta_mes,va_obs,cible,vit_tete_est,t_coupe,n_imp,action,zero_est,quiet_on,poussee_est\n")
    try:
        while (tp := time.time() - t0) < ATT + DMAX:
            tampon += s.read(8192)
            if not tampon.endswith(b"\n") and len(tampon) < 64: time.sleep(0.0003)
            *lignes, tampon = tampon.split(b"\n")
            for l in lignes:
                l = l.strip()
                if not l: continue
                txt = l.decode(errors="replace"); f.write("%.4f %s\n" % (tp, txt)); n += 1
                if txt.startswith("#C,"):
                    c = txt.split(","); us, p_, vb = int(c[1]), int(c[2]), float(c[4])
                    if pas0 is None: pas0 = round(p_ / 2400) * 2400
                    a = (p_ - pas0) * PAS
                    hist = (hist + [(us, p_)])[-11:]
                    if len(hist) >= 11 and hist[-1][0] > hist[0][0]:
                        wv = (hist[-1][1] - hist[0][1]) * 0.15 / ((hist[-1][0] - hist[0][0]) / 1e6)
                        if abs(wv) > 900: arret = f"bras {wv:+.0f} °/s"
                    # bus hors plage sous gaz pendant > 6 ms (3 mesures #C) : les creux de 3 ms à l'enclenchement du hacheur
                    # de freinage (#H, jusqu'à 9,8 V) ne coupent plus ; un vrai décrochage de la LRS dure bien plus (15/11, rl-banc2)
                    n_bas = n_bas + 1 if (gaz and not (10.0 < vb < 13.8)) else 0
                    if n_bas >= 3: arret = f"bus {vb:.2f} V (3 mesures)"
                    t_c = tp
                elif txt.startswith("#S,"):
                    c = txt.split(",")
                    t_s = tp
                    phi = -(int(c[2]) - PHI0) * PASS
                    w = -int(c[3]) * PASS                       # registre de vitesse (pas/s, signé)
            if mode == "attente" and pas0 is None and tp > 2.0 and not reset_fait:   # ESP32 muet (vu le 15/11) : redémarrage normal
                s.dtr = False; s.rts = True; time.sleep(0.1); s.rts = False; reset_fait = True
                f.write("%.4f #reset ESP32 (muet)\n" % tp); time.sleep(3.0); s.reset_input_buffer(); env("l1"); env("s")
            if tp - t_c > 0.3 and tp - t_l1 > 0.5:          # pas de mesure du codeur : relance du log rapide (perdu au démarrage de l'ESP32)
                env("l1"); t_l1 = tp; f.write("%.4f #relance l1\n" % tp)
            if mode != "attente" and tp - t_c > 0.25 and not arret: arret = "plus de mesure du codeur (#C)"
            if mode == "attente" and tp >= ATT and pas0 is None: arret = "aucune mesure du codeur avant le départ"
            if SUP and mode != "attente" and tp-t_s>.25 and not arret:arret="plus de mesure servo (#S)"
            if arret:
                for _ in range(5): env("s"); time.sleep(0.01)
                f.write("%.4f #ARRET %s\n" % (tp, arret)); print("\nARRÊT :", arret); break
            if tp - t_dec < TS:
                continue
            dt_r = tp - t_dec if t_dec else TS
            t_dec = t_dec + TS if tp - t_dec < 2 * TS else tp     # cadence fixe à 100 Hz (rattrape les retards)
            if a_prec is not None:
                v += KF * ((a - a_prec) / dt_r - v)                # vitesse avec l'intervalle réel
            a_prec = a
            d = (a - math.pi + math.pi) % (2 * math.pi) - math.pi
            if JOY:   # lecture de la manette à chaque décision (B = fin dans tous les modes)
                try:
                    for ev in joy_dev.read():
                        if ev.type == EC.EV_ABS and ev.code == EC.ABS_X:
                            x_ = (ev.value - joy_mid) / joy_half; joy_x = 0.0 if abs(x_) < 0.08 else max(-1.0, min(1.0, x_))
                        elif ev.type == EC.EV_KEY and ev.value == 1 and ev.code == EC.BTN_SOUTH:
                            joy_x = 0.0; f.write("%.4f #JOY A\n" % tp)
                        elif ev.type == EC.EV_KEY and ev.value == 1 and ev.code == EC.BTN_EAST:
                            mode = "fin"; t_tenu = tp - TENUE; f.write("%.4f #FIN bouton B\n" % tp)
                except BlockingIOError:
                    pass
                except OSError:
                    mode = "fin"; t_tenu = tp - TENUE; f.write("%.4f #FIN manette perdue\n" % tp)
            E = (0.5 * v * v + W02 * (1 - math.cos(a))) / (2 * W02)
            if mode == "attente" and tp >= ATT: mode = "pompe"
            en_boucle = bool(BOUCLES) and mode == "pompe" and tp < ATT + BOUCLES[1]
            e_cible = BOUCLES[0] if en_boucle else EREF
            if mode == "pompe" and not en_boucle and abs(d) < SEUIL and abs(v) < VMAX: mode = "lqr"; t_tenu = tp; f.write("%.4f #BASCULE\n" % tp)
            elif mode == "lqr" and abs(d - dref) > SORTIE: mode = "pompe"; t_tenu = None; dref = 0.0; f.write("%.4f #SORTIE\n" % tp)
            if POUSSEES and mode == "lqr" and ip < len(POUSSEES) and t_pousse is None and tp - t_tenu > 5.0:
                t_pousse = tp; f.write("%.4f #POUSSEE %d ms signe %+d\n" % (tp, POUSSEES[ip], sg_p))
            if t_pousse is not None and tp - t_pousse > POUSSEES[ip] / 1000:
                t_pousse = None; ip += 1; sg_p = -sg_p; t_tenu = tp
            if POUSSEES and mode == "lqr" and ip >= len(POUSSEES) and tp - t_tenu > 5.0:
                mode = "fin"; t_tenu = tp - TENUE; f.write("%.4f #FIN poussées terminées\n" % tp)
            if not POUSSEES and not CONSIGNES and not POLS and mode == "lqr" and tp - t_tenu > TENUE:
                mode = "fin"; f.write("%.4f #FIN tenu %.1f s\n" % (tp, TENUE)); print(f"\ntenu {TENUE:.0f} s : fin")
            gaz_p = gaz
            if CG and mode == "lqr" and not CG.actif and tp - t_tenu > T_APRES and abs(d) < math.radians(5):
                CG.demarrer(a, phi, u_prec, gaz / 1000.0); mode = "tete"; f.write("%.4f #TETE bascule\n" % tp)
            if SUP and mode in ("pompe", "lqr"):
                if not SUP.actif:
                    SUP.demarrer(a, phi, u_prec, gaz_p / 1000.0, v)
                    f.write("%.4f #SUP_DEBUT\n" % tp)
                if SUP.k>=600 and abs(d)>math.radians(10) and os.environ.get('SUPERVISEUR_OMBRE')!='1':
                    for _ in range(5):env('s');time.sleep(.01)
                    f.write('%.4f #ARRET perte V3 >10 deg\n'%tp);break
                u, gf = SUP.commande(a, phi, v); gaz = int(round(1000 * gf))
                f.write("%.4f #U,%s\n" % (tp, SUP.journal()))
            elif mode == "tete":
                u, gf = CG.commande(a, phi); gaz = int(round(1000 * gf))
                f.write("%.4f #T,%s\n" % (tp, CG.journal()))
                if abs(d) > math.radians(10):
                    mode = "pompe"; t_tenu = None; CG.actif = False; f.write("%.4f #TETE perdu %.2f s après coupure\n" % (tp, CG.t_coupe))
            elif POLS and mode in ("pompe", "lqr"):
                # politique de suivi avec aperçu (rl_suivi) : programme connu d'avance, consigne + δ_ref(t+0,1/0,2/0,4 s)
                if t_c0 is None and mode == "lqr": t_c0 = tp + 3.0
                ts_ = tp - t_c0 if t_c0 is not None else -1.0
                dref, ap_ = PROG.pas(ts_)
                u, gf = POLS.commande(a, v, phi, u_prec, gaz_p / 1000.0, dref, ap_); gaz = int(round(1000 * gf))
                f.write("%.4f #K,%.4f,0,0,0\n" % (tp, dref))
                if ts_ > DUREE_PROG + 3: mode = "fin"; t_tenu = tp - TENUE; f.write("%.4f #FIN programme\n" % tp)
            elif mode == "lqr" and CONSIGNES:
                if t_c0 is None: t_c0 = tp + 3.0
                if JOY:
                    cible = -math.radians(30) * joy_x          # joystick à droite → bras vers la droite vu du codeur (δ < 0, sens non vérifié au banc)
                elif SINUS:
                    ts_ = tp - t_c0
                    cible = math.radians(SINUS[0]) * math.sin(2 * math.pi * SINUS[1] * ts_) if 0 <= ts_ < SINUS[2] else 0.0
                    if ts_ > SINUS[2] + 5: mode = "fin"; t_tenu = tp - TENUE; f.write("%.4f #FIN sinus\n" % tp)
                else:
                    k_c = int((tp - t_c0) // 5) if tp >= t_c0 else -1
                    cible = math.radians(CONSIGNES[min(k_c, len(CONSIGNES) - 1)]) if k_c >= 0 else 0.0
                    if k_c >= len(CONSIGNES) + 1: mode = "fin"; t_tenu = tp - TENUE; f.write("%.4f #FIN consignes\n" % tp)
                rampe = math.radians(200 if SINUS else 20) * TS
                dref += max(-rampe, min(rampe, cible - dref))
                dg_ = math.degrees(dref); dds = [r[0] for r in TAB]
                j = max(0, min(len(TAB) - 2, next((i for i in range(len(dds)) if dds[i] > dg_), len(dds) - 1) - 1)); x = (dg_ - dds[j]) / (dds[j + 1] - dds[j])
                peq = (1 - x) * TAB[j][1] + x * TAB[j + 1][1]; geq = (1 - x) * TAB[j][2] + x * TAB[j + 1][2]
                Kc = [(1 - x) * TAB[j][3][i] + x * TAB[j + 1][3][i] for i in range(5)]
                if abs(d - dref) > SORTIE:
                    mode = "pompe"; t_tenu = None; dref = 0.0; f.write("%.4f #SORTIE consigne\n" % tp)
                    u = 0.0; gaz = GP
                    if POL: u, gf = POL.commande(a, v, phi, u_prec, gaz_p / 1000.0); gaz = int(round(1000 * gf))
                elif POL:                                       # politique RL à consigne (rl_banc) : δ_ref en entrée
                    u, gf = POL.commande(a, v, phi, u_prec, gaz_p / 1000.0, delta_ref=dref); gaz = int(round(1000 * gf))
                else:
                    vref = (dref - dref_p) / TS; aref = (vref - vref_p) / TS; dref_p, vref_p = dref, vref
                    uff = 0.0
                    if SINUS:
                        aref_f += 0.2 * (aref - aref_f)
                        uff = -aref_f / max(W02 * 0.5434 * tss(geq + dgaz) * math.cos(peq), 1.0)
                    else:
                        vref = 0.0
                    u = peq + uff - (Kc[0] * (d - dref) + Kc[1] * (v - vref) + Kc[4] * (u_prec - peq - uff))
                    exces = (abs(u_prec) - abs(peq)) if abs(peq) > math.radians(3) else 0.0
                    dgaz = max(-0.10, min(0.25, dgaz + 0.8 * exces * TS))
                    gaz = int(round(1000 * max(0.0, min(0.80, geq + dgaz))))
                f.write("%.4f #K,%.4f,%.4f,%.4f,%.4f\n" % (tp, dref, peq, geq, dgaz))
            elif mode in ("pompe", "lqr") and POL:
                u, gf = POL.commande(a, v, phi, u_prec, gaz / 1000.0); gaz = int(round(1000 * gf))
            elif mode == "lqr" and ECO:
                ge = G0H_E if tp - t_tenu < TDESC_E else max(GECO_E, G0H_E - VDESC_E * (tp - t_tenu - TDESC_E))
                ke = k_de_gaz(ge)
                # intégrale de biais (KBIAIS) : tête nulle en moyenne, le bras se décale pour que la gravité équilibre le couple parasite
                if KBIAIS: biais = max(-math.radians(5), min(math.radians(5), biais - KBIAIS * u_prec * TS))
                u = -(ke[0] * (d - biais) + ke[1] * v + ke[2] * u_prec); gaz = int(round(1000 * ge))
            elif mode == "lqr":
                if KBIAIS and t_pousse is None: biais = max(-math.radians(5), min(math.radians(5), biais - KBIAIS * u_prec * TS))
                u = -(K[0] * (d - biais) + K[1] * v + K[2] * phi + K[3] * w + K[4] * u_prec); gaz = G0
            elif mode == "pompe" and ECO:
                sv_ = math.copysign(1, v) if abs(v) > 0.05 else (-math.copysign(1, phic) if phic else 1.0)   # immobile : tête gardée
                sens = 1.0 if E < EREF else (-1.0 if E > EREF + DE_E else 0.0)
                u = -PHP_E * sv_ * sens; phic = u if u else phic
                dans = abs((a + math.pi) % (2 * math.pi) - math.pi) < WIN_E
                gaz = int(round(1000 * (GP_E if (dans and sens != 0) else GID_E)))
            elif mode == "pompe":
                sg = math.copysign(1, v * (e_cible - E)) if abs(v) > 0.05 else (math.copysign(1, phic) if phic else -1.0)
                u = -PHM * sg; phic = u; gaz = GP
            elif mode == "fin" and GEL_TETE:
                u = u_prec; gaz = 0                             # coupure du gaz, tête figée (essai de « garage » moteur coupé)
            else:
                u = 0.0; gaz = 0
            if t_pousse is not None and mode == "lqr":
                u = sg_p * PHM                                  # poussée logicielle : tête forcée
                if PG_POUSSEE: gaz = PG_POUSSEE                 # POUSSEE_GAZ (‰) : gaz forcé aussi pendant la poussée
            u = max(-PHM, min(PHM, u))
            gaz = min(gaz, GAZ_PLAFOND)                     # plafond du banc (15/11 : 65 %, limite de la LRS en régime)
            if os.environ.get("SUPERVISEUR_OMBRE") == "1": u = 0.0; gaz = 0
            if BLANC: gaz = 0
            env(f"v{int(round(PHI0 - u / PASS))}")
            env(f"g{gaz}" if gaz else "s")
            u_prec = u
            f.write("%.4f #L,%s,%.4f,%.3f,%.4f,%.3f,%.3f,%.4f,%d\n" % (tp, mode, a, v, phi, w, E, u, gaz))
            if mode == "fin" and tp - t_tenu > TENUE + 3: break
            if int(tp * 10) % 5 == 0:
                print(f"\r{tp:5.1f} s {mode:7s} α {math.degrees(a):+8.1f}°  écart haut {math.degrees(d):+7.1f}°  E {E:4.2f}  gaz {gaz/10:.0f} %   ", end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        for _ in range(5): env("s"); time.sleep(0.02)
        env(f"v{PHI0}"); env("l0")
if SUP and SUP.timings:
    import numpy as np
    ts_ms = np.asarray(SUP.timings) * 1000
    with open(fichier, "a") as f:
        f.write("#TEMPS_SUPERVISEUR " + json.dumps(dict(n=len(ts_ms), ms_mean=float(ts_ms.mean()), ms_p99=float(np.percentile(ts_ms,99)), ms_max=float(ts_ms.max()))) + "\n")
print(f"\n{fichier} : {n} lignes")
