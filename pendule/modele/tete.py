"""[tete_seule] Modèle linéaire moteur coupé, conception LQR/Kalman (tête seule), contrôleur vectorisé JAX, outils d'évaluation.

Conventions de rl_banc2/env_jax.py : α = θ − π (π au sommet), δ = α − π, φ tête (rad), décision 10 ms, 20 sous-pas de 0,5 ms,
la commande calculée au pas k s'applique au pas k+1 puis passe par le retard du servo (19 sous-pas au nominal).

Modèle de conception (linéarisé au sommet, φ ≈ 0, gaz 0, sans frottement sec) :
    δ̈ = ω0²(δ + r2 φ) − K φ̈ − b_J δ̇ + d,   K = κ + η,  r2 = η g /(a ω0²)
    φ̈ = ω_s²(c − φ) − (g_s + b_s) φ̇          (servo linéaire, sans butée d'accélération ni frottement)
d = perturbation constante en coordonnées MESURÉES (= couple parasite − ω0²·biais du codeur), estimée par le Kalman.
État augmenté au début d'un pas : X = [δ, δ̇, φ, φ̇, u_{k−1}, u_{k−2}, u_{k−3}], X_{k+1} = A X_k + B u_k + Bd d.
"""
import sys
import numpy as np
import scipy.linalg as sl
import os
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)

sys.path.insert(0, PENDULE_RL + "/sim_fidele")
import env_fidele as E   # noqa: E402  [sim_fidele]

TS, H, NSOUS = E.TS, E.H, E.NSOUS
NX = 7


def params_nom():
    return {k: float(v) for k, v in E.params_nominaux().items()}


def r2_de(p):
    return p["eta"] * E.G / (E.A * p["w02"])


def modele_continu(p, frott_lin=0.0, te=0.0):
    """Matrices continues (δ, δ̇, φ, φ̇) et colonne de commande servo. frott_lin : amortissement visqueux équivalent ajouté
    (C_J/ε pour le régime « collé » du modèle tanh). te = poussée/mgr (gaz constant, pour le fondu) : couple −ω0² a te φ."""
    w02, r2, K = p["w02"], r2_de(p), p["kap"] + p["eta"]
    ws2, gs = p["s_ws"] ** 2, p["s_g"] + p["s_b"]
    # φ̈ = ws2 (c − φ) − gs φ̇ ; δ̈ = w02 δ + w02 (r2 − A te) φ − K φ̈ − bJ δ̇
    Ac = np.zeros((4, 4)); Bc = np.zeros(4)
    Ac[0, 1] = 1; Ac[2, 3] = 1
    Ac[3, 2] = -ws2; Ac[3, 3] = -gs; Bc[3] = ws2
    Ac[1, 0] = w02; Ac[1, 1] = -p["bJ"] - frott_lin
    Ac[1, 2] = w02 * (r2 - E.A * te) - K * Ac[3, 2]; Ac[1, 3] = -K * Ac[3, 3]; Bc1 = -K * Bc[3]
    Bc = Bc.copy(); Bc[1] = Bc1
    return Ac, Bc


def modele_discret(p, nds=None, frott_lin=0.0, te=0.0):
    """Modèle discret exact par sous-pas (ZOH sur 0,5 ms, même calendrier de retard que env_jax.avancer)."""
    if nds is None:
        nds = int(round(p["s_td"] / H)) + 1
    Ac, Bc = modele_continu(p, frott_lin, te)
    M = sl.expm(np.block([[Ac, Bc[:, None], np.array([[0], [1], [0], [0]])], [np.zeros((2, 6))]]) * H)
    Ah, Bh, Dh = M[:4, :4], M[:4, 4], M[:4, 5]
    A = np.zeros((NX, NX)); Bd = np.zeros(NX)
    # au début du pas : hphi = [u_{k−1}, u_{k−2}, u_{k−3}] (indices 4, 5, 6) ; sous-pas j → hphi[clip(−((j − nds)//20), 0, 3)]
    Phi = np.eye(4); G = np.zeros((4, 3)); Gd = np.zeros(4)
    for j in range(NSOUS):
        i = int(np.clip(-((j - nds) // NSOUS), 0, 2))
        Phi, G, Gd = Ah @ Phi, Ah @ G, Ah @ Gd + Dh
        G[:, i] += Bh
    A[:4, :4] = Phi; A[:4, 4:] = G; Bd[:4] = Gd
    A[5, 4] = 1; A[6, 5] = 1                     # décalage de l'historique ; u_k entre en position 4
    B = np.zeros(NX); B[4] = 1
    return A, B, Bd


def lqr(A, B, Q, R, N=None):
    """LQR discret mono-entrée avec terme croisé N (coût x'Qx + 2x'N u + R u²)."""
    N = np.zeros(len(B)) if N is None else N
    P = sl.solve_discrete_are(A, B[:, None], Q, np.array([[R]]), s=N[:, None])
    return (B @ P @ A + N) / (R + B @ P @ B)


def concevoir(p=None, q=(1.0, 0.05, 0.0, 0.0), r=1e-4, nds=None, frott_lin=0.0, te=0.0,
              qw=(0.3, 0.05), rv=(None, None), qd=0.05, rdu=0.0):
    """Retourne un dict de matrices pour le contrôleur LQG (gains, Kalman stationnaire avec perturbation d).
    q = poids (δ, δ̇, φ, φ̇) ; r = poids de u (rad²) ; qw = écarts-types du bruit de processus (accélération du bras rad/s²
    sur 10 ms, φ rad) ; rv = écarts-types de mesure (δ, φ) ; qd = marche aléatoire de d (rad/s² par √s)."""
    p = p or params_nom()
    A, B, Bd = modele_discret(p, nds, frott_lin, te)
    Q = np.diag(list(q) + [rdu, 0, 0])          # rdu : pénalité de (u_k − u_{k−1})², u_{k−1} = X[4]
    N = np.zeros(NX); N[4] = -rdu
    Kc = lqr(A, B, Q, r + rdu, N)
    # Kalman sur l'état augmenté [X, d]
    Aa = np.zeros((NX + 1, NX + 1)); Aa[:NX, :NX] = A; Aa[:NX, NX] = Bd; Aa[NX, NX] = 1
    Ba = np.append(B, 0)
    C = np.zeros((2, NX + 1)); C[0, 0] = 1; C[1, 2] = 1
    sa = rv[0] if rv[0] is not None else E.QA / np.sqrt(12) * 1.2
    sp = rv[1] if rv[1] is not None else np.radians(0.3)
    Wn = np.zeros((NX + 1, NX + 1))
    Wn[:NX, :NX] = qw[0] ** 2 * np.outer(Bd, Bd)
    Wn[2, 2] += qw[1] ** 2 * 0.01; Wn[3, 3] += (qw[1] * 30) ** 2 * 0.01
    Wn[NX, NX] = qd ** 2 * TS
    Vn = np.diag([sa ** 2, sp ** 2])
    P = sl.solve_discrete_are(Aa.T, C.T, Wn, Vn)
    L = P @ C.T @ np.linalg.inv(C @ P @ C.T + Vn)          # gain de correction (forme a posteriori)
    # consigne pour d constant : δ_ss = −d/ω0², φ = 0, u = 0 → u = −Kc (X − X_ss)
    xss_d = np.zeros(NX); xss_d[0] = -1.0 / p["w02"] * (1.0)   # par unité de d (approximation statique, b_J sans effet)
    return dict(A=Aa, B=Ba, C=C, L=L, K=Kc, xss_d=xss_d, A7=A, B7=B, Bd=Bd)


def poles_boucle(M):
    A, B, K = M["A7"], M["B7"], M["K"]
    return np.linalg.eigvals(A - np.outer(B, K))


# ------------------------------------------------------------------------------------------- contrôleur JAX vectorisé
def ctrl_init(n, M, d0=None, x0=None):
    import jax.numpy as jnp
    xh = jnp.zeros((n, NX + 1))
    if x0 is not None:
        xh = xh.at[:, :4].set(x0)
    if d0 is not None:
        xh = xh.at[:, NX].set(d0)
    return xh


def ctrl_pas(xh, y, u_prec, M, phi_max=E.PHI_MAX, u_sat=None):
    """Un pas du LQG : xh = estimation a priori (n, 8) pour l'instant présent, y = (δm, φm) (n, 2), u_prec = commande du pas
    précédent (déjà dans xh[:, 4] par la prédiction). Retourne (u, xh_prédit pour le pas suivant)."""
    import jax.numpy as jnp
    A, B, C, L, K, xs = (jnp.asarray(M[k], jnp.float32) for k in ("A", "B", "C", "L", "K", "xss_d"))
    innov = y - xh @ C.T
    xe = xh + innov @ L.T                                   # a posteriori
    d = xe[:, NX]
    err = xe[:, :NX] - d[:, None] * xs[None, :]
    u = -(err @ K)
    u = jnp.clip(u, -phi_max, phi_max)
    if u_sat is not None:
        u = jnp.clip(u, -u_sat, u_sat)
    xh2 = xe @ A.T + u[:, None] * B[None, :]
    return u, xh2, xe


# =========================================================================================== contrôleur v2 : observateur en z
# z = δ + κ φ + η sin φ  (ż ≈ moment cinétique du bras + tête, indépendant du modèle du servo)
# ż' = ω0² G(δ, φ) − b_J ż + d,  G = −(1 − r2) sin(π+δ) − r2 sin(π+δ+φ) = (1 − r2) sin δ + r2 sin(δ + φ)
def g_tete(p, phi):
    return p["kap"] * phi + p["eta"] * np.sin(phi)


def modele_z_discret(p, nds=None, frott_lin=0.0, te=0.0):
    """Modèle linéaire discret en coordonnées [z, ż, φ, φ̇, u1, u2, u3] (pour la conception du LQR)."""
    A, B, Bd = modele_discret(p, nds, frott_lin, te)
    K = p["kap"] + p["eta"]
    Tm = np.eye(NX); Tm[0, 2] = K; Tm[1, 3] = K           # [z, ż] = [δ + Kφ, δ̇ + Kφ̇]
    Ti = np.linalg.inv(Tm)
    return Tm @ A @ Ti, Tm @ B, Tm @ Bd


def concevoir_z(p=None, q=(1.0, 0.05, 0.0, 0.0), r=1e-4, rdu=0.0, nds=None, frott_lin=0.0,
                qa=0.3, qd=0.05, sz=None, phi_dot=True, te=0.0):
    """LQR en coordonnées z + Kalman stationnaire 3 états [z, ż, d] (entrée connue : g(φ mesuré)).
    q = poids (z, ż, φ, φ̇)."""
    p = p or params_nom()
    Az, Bz, Bdz = modele_z_discret(p, nds, frott_lin, te)
    Q = np.diag(list(q) + [rdu, 0, 0]); N = np.zeros(NX); N[4] = -rdu
    Kc = lqr(Az, Bz, Q, r + rdu, N)
    # Kalman réduit : ż' = w02 z − bJ ż − w02 g + d   (linéarisé : G ≈ δ + r2 φ, δ = z − g(φ) − … ; ici entrée u_g = g_lin(φ))
    w02 = p["w02"]
    Ac = np.array([[0, 1, 0], [w02, -p["bJ"] - frott_lin, 1], [0, 0, 0]])
    Bc = np.array([0, -w02, 0])
    Mx = sl.expm(np.block([[Ac, Bc[:, None]], [np.zeros((1, 4))]]) * TS)
    Ad, Bdg = Mx[:3, :3], Mx[:3, 3]
    C = np.array([[1.0, 0, 0]])
    s_z = sz if sz is not None else np.sqrt((E.QA ** 2) / 12 * 1.5 + ((p["kap"] + p["eta"]) * np.radians(0.3)) ** 2)
    Gw = np.array([TS ** 2 / 2, TS, 0])
    W = qa ** 2 * TS * np.outer(Gw, Gw) / TS ** 2 * TS  # bruit d'accélération qa (rad/s²) sur le pas
    W = qa ** 2 * np.outer(Gw, Gw)
    W[2, 2] += qd ** 2 * TS
    P = sl.solve_discrete_are(Ad.T, C.T, W, np.array([[s_z ** 2]]))
    L = (P @ C.T / (C @ P @ C.T + s_z ** 2))[:, 0]
    return dict(Kc=Kc, Ad=Ad, Bg=Bdg, L=L, w02=w02, kap=p["kap"], eta=p["eta"], r2=r2_de(p), K=p["kap"] + p["eta"],
                Az=Az, Bz=Bz, phi_dot=float(phi_dot))


def obs_z_init(n, z0, d0=0.0):
    import jax.numpy as jnp
    return jnp.stack([z0, jnp.zeros(n), jnp.zeros(n) + d0], -1)


def ctrl_z_pas(xz, y_d, y_phi, phi_dot, hist, M, phi_max=E.PHI_MAX):
    """xz = estimation a priori [z, ż, d] (n, 3) ; y_d, y_phi mesures ; phi_dot estimée (n,) ; hist = (u1, u2, u3) (n, 3)
    = commandes des pas k−1, k−2, k−3. Retourne (u, xz_prédit, xz_a_posteriori, g_φ)."""
    import jax.numpy as jnp
    zm = y_d + M["kap"] * y_phi + M["eta"] * jnp.sin(y_phi)
    L = jnp.asarray(M["L"], jnp.float32)
    xe = xz + (zm - xz[:, 0])[:, None] * L[None, :]
    z, zd, d = xe[:, 0], xe[:, 1], xe[:, 2]
    # consigne pour d : z_ss = g(0) − d/w02 = −d/w02 (φ = 0)
    Kc = jnp.asarray(M["Kc"], jnp.float32)
    zr = z + d / M["w02"]
    u = -(Kc[0] * zr + Kc[1] * zd + Kc[2] * y_phi + Kc[3] * phi_dot * M["phi_dot"] + Kc[4] * hist[:, 0] + Kc[5] * hist[:, 1] + Kc[6] * hist[:, 2])
    u = jnp.clip(u, -phi_max, phi_max)
    # prédiction : entrée « gravité de la tête » non linéaire, δ = z − κφ − η sin φ
    w02, r2 = M["w02"], M["r2"]
    dl = z - M["kap"] * y_phi - M["eta"] * jnp.sin(y_phi)
    Gnl = (1 - r2) * jnp.sin(dl) + r2 * jnp.sin(dl + y_phi)
    # linéaire équivalent : w02 z − w02 g_lin ; on corrige l'écart non linéaire comme une entrée
    corr = w02 * (Gnl - z)                                   # = −w02·g_eff(φ) + termes non linéaires
    Ad, Bg = jnp.asarray(M["Ad"], jnp.float32), jnp.asarray(M["Bg"], jnp.float32)
    xz2 = xe @ Ad.T + (-corr / w02)[:, None] * Bg[None, :]
    return u, xz2, xe


# =========================================================================================== observateur v3 : prédiction non linéaire
def predire_jax(xe, ph, wh, cs, p):
    """Prédit [z, ż, d] au pas suivant en intégrant le modèle NON LINÉAIRE complet (env_jax.sous_pas : servo, bras, frottements,
    gaz 0, d comme accélération extérieure) sur les 20 sous-pas. xe a posteriori (n, 3), (ph, wh) servo a posteriori,
    cs (20, n) commandes vues par le servo. p : dict de paramètres (n,)."""
    import jax, jax.numpy as jnp
    z, zd, d = xe[:, 0], xe[:, 1], xe[:, 2]
    K = p["kap"] + p["eta"] * jnp.cos(ph)
    a = jnp.pi + z - p["kap"] * ph - p["eta"] * jnp.sin(ph)
    v = zd - K * wh
    x = (a, v, ph, wh, jnp.zeros_like(z))
    def corps(x, c):
        return E.sous_pas(p, x, c, 0.0, d), None
    x, _ = jax.lax.scan(corps, x, cs)
    a, v, ph2, wh2, _ = x
    z2 = (a - jnp.pi) + p["kap"] * ph2 + p["eta"] * jnp.sin(ph2)
    zd2 = v + (p["kap"] + p["eta"] * jnp.cos(ph2)) * wh2
    return jnp.stack([z2, zd2, d], -1), ph2, wh2


def loi_z(xe, phi, wphi, hist, M, phi_max=E.PHI_MAX):
    import jax.numpy as jnp
    Kc = M["Kc"]
    zr = xe[:, 0] + xe[:, 2] / M["w02"]
    u = -(Kc[0] * zr + Kc[1] * xe[:, 1] + Kc[2] * phi + Kc[3] * wphi * M["phi_dot"]
          + Kc[4] * hist[:, 0] + Kc[5] * hist[:, 1] + Kc[6] * hist[:, 2])
    return jnp.clip(u, -phi_max, phi_max)


def predire_gaz_jax(xe, ph, wh, cs, gz, tt, cg_sub, p):
    """Comme predire_jax, avec le gaz : gz = gaz à l'ESC (après rampe) au début du pas, tt = poussée/mgr, cg_sub (20, n) = gaz
    commandé vu par l'ESC à chaque sous-pas (déjà retardé). Rampe du firmware et constante de temps comme env_jax (tension
    nominale V0 − kV gaz²)."""
    import jax, jax.numpy as jnp
    z, zd, d = xe[:, 0], xe[:, 1], xe[:, 2]
    K = p["kap"] + p["eta"] * jnp.cos(ph)
    a = jnp.pi + z - p["kap"] * ph - p["eta"] * jnp.sin(ph)
    v = zd - K * wh
    def corps(c, u):
        x, gz = c
        cs_, cg = u
        gz = gz + jnp.clip(cg - gz, -E.DESCENTE, E.MONTEE)
        return (E.sous_pas(p, x, cs_, gz, d), gz), None
    (x, gz), _ = jax.lax.scan(corps, ((a, v, ph, wh, tt), gz), (cs, cg_sub))
    a, v, ph2, wh2, tt2 = x
    z2 = (a - jnp.pi) + p["kap"] * ph2 + p["eta"] * jnp.sin(ph2)
    zd2 = v + (p["kap"] + p["eta"] * jnp.cos(ph2)) * wh2
    return jnp.stack([z2, zd2, d], -1), ph2, wh2, gz, tt2


def table_gains(p=None, te_grille=(0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3), **kw):
    """Gains LQR (coordonnées z) pour une grille de poussée te (= T/mgr) → tableau (n_te, 7)."""
    p = p or params_nom()
    Ks = [concevoir_z(p, te=te, **kw)["Kc"] for te in te_grille]
    return np.array(te_grille), np.array(Ks)
