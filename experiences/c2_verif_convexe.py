"""Volet C2 (reproductions) — vérification préliminaire : guidage convexe 3 DDL (convexification sans perte).

Deux cas publiés, pour fixer les chiffres de référence des reproductions R1 et R2 :
  1. Açıkmeşe & Ploen 2007, JGCD 30(5), section V (Mars) : tf = 81 s, ergols = 399,5 kg ;
     réimplémentation ouverte (beriltatli/powered-descent) : 79,2 s / 403,6 kg à N = 50.
  2. Étage réutilisable de classe CALLISTO, cas « benchmark » de Lee & Lee 2023
     (Proc. IMechE G 237(8), doi:10.1177/09544100221138350), repris par Carradori 2024
     (MSc TU Delft) : 6 DDL avec ailerons, tf = 12,12 s, ergols = 247,40 kg
     (Carradori : 12,23 s / 242,72 kg). Ici en 3 DDL (point matériel, sans aéro ni ailerons)
     → borne basse attendue, à peine en dessous.

Méthode : variables (r, v, z = ln m, u = T/m, σ), relaxation ‖u‖ ≤ σ, bornes de poussée
linéarisées autour de z0(t) (Açıkmeşe & Ploen 2007, éq. 34-36), maximiser la masse finale,
balayage de tf (recherche unidimensionnelle). Solveur Clarabel via cvxpy.

Usage : PYTHONPATH=<dossier avec cvxpy> python experiences/c2_verif_convexe.py
Sortie : experiences/resultats_c2/verif_convexe.json
"""
import json
import pathlib

import cvxpy as cp
import numpy as np

G0 = 9.807  # A&P 2007 (texte après l'éq. 2)


def guidage(r0, v0, m_wet, m_dry, isp, rho1, rho2, g, tf, N=60, omega=None,
            glide_deg=None, tilt_deg=None, vmax=None, poussee_finale_verticale=False,
            cos_inclinaison_moteurs=1.0):
    """Résout le SOCP à tf fixé. Axe 0 = vertical. Retourne (masse finale, solution) ou None."""
    # débit massique : la poussée utile ρ est la projection de moteurs inclinés (A&P 2007 : φ = 27°)
    alpha = 1.0 / (isp * G0 * cos_inclinaison_moteurs)
    dt = tf / N
    t = np.arange(N + 1) * dt
    r = cp.Variable((N + 1, 3))
    v = cp.Variable((N + 1, 3))
    z = cp.Variable(N + 1)
    u = cp.Variable((N + 1, 3))
    s = cp.Variable(N + 1)
    W = np.zeros((3, 3))
    if omega is not None:  # rotation de la planète : a = -2ω×v - ω×(ω×r)
        w = np.asarray(omega)
        S = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
        W = S
    cons = [r[0] == r0, v[0] == v0, z[0] == np.log(m_wet),
            r[N] == 0, v[N] == 0, z[N] >= np.log(m_dry)]
    gv = np.asarray(g)
    for k in range(N):
        acc_k = u[k] + gv - (2 * (W @ v[k]) + W @ W @ r[k])
        acc_k1 = u[k + 1] + gv - (2 * (W @ v[k + 1]) + W @ W @ r[k + 1])
        cons += [v[k + 1] == v[k] + dt / 2 * (acc_k + acc_k1),
                 r[k + 1] == r[k] + dt / 2 * (v[k] + v[k + 1]) - dt**2 / 12 * (acc_k1 - acc_k),
                 z[k + 1] == z[k] - alpha * dt / 2 * (s[k] + s[k + 1])]
    z0 = np.log(np.maximum(m_wet - alpha * rho2 * t, m_dry))
    mu1 = rho1 * np.exp(-z0)
    mu2 = rho2 * np.exp(-z0)
    for k in range(N + 1):
        dz = z[k] - z0[k]
        cons += [cp.norm(u[k]) <= s[k],
                 s[k] >= mu1[k] * (1 - dz + cp.square(dz) / 2),
                 s[k] <= mu2[k] * (1 - dz),
                 z[k] >= z0[k]]
        if tilt_deg is not None:
            cons += [u[k, 0] >= np.cos(np.radians(tilt_deg)) * s[k]]
        if vmax is not None:
            cons += [cp.norm(v[k]) <= vmax]
        if glide_deg is not None and k < N:
            cons += [cp.norm(r[k, 1:]) <= r[k, 0] / np.tan(np.radians(glide_deg))]
    if poussee_finale_verticale:
        cons += [u[N, 1:] == 0]
    prob = cp.Problem(cp.Maximize(z[N]), cons)
    try:
        prob.solve(solver=cp.CLARABEL)
    except cp.SolverError:
        return None
    if prob.status not in ("optimal", "optimal_inaccurate"):
        return None
    m = np.exp(z.value)
    T = np.linalg.norm(u.value, axis=1) * m
    return float(m[-1]), dict(t=t.tolist(), m=m.tolist(), T=T.tolist(),
                              r=r.value.tolist(), v=v.value.tolist())


def balayage(cas, tfs, **kw):
    meilleurs = None
    table = []
    for tf in tfs:
        res = guidage(tf=tf, **cas, **kw)
        mf = None if res is None else res[0]
        table.append((float(tf), mf))
        if mf is not None and (meilleurs is None or mf > meilleurs[1]):
            meilleurs = (float(tf), mf, res[1])
    return meilleurs, table


def affiner(cas, tf_c, pas, **kw):
    tfs = np.arange(tf_c - 2 * pas, tf_c + 2.01 * pas, pas / 5)
    return balayage(cas, tfs, **kw)


def mci_etage(m_prop, m_prop0=1250.0, of=2.56):
    """CdG et inertie latérale de l'étage (Carradori 2024, éq. 3.37-3.41 et tableau 3.2 ;
    rapport O/F 2,56 de Simplício et al.). Hypothèse : réservoirs pleins à m_prop0 = 1 250 kg."""
    h_f, h_o, d_f, d_o, r_t, h_dry, JN_dry, m_dry = 1.2, 5.4, 3.3, 5.97, 0.7, 3.585, 39000.0, 2750.0
    eta = m_prop / m_prop0
    m_f, m_o = m_prop / (1 + of), m_prop * of / (1 + of)
    hf, ho = eta * d_f, eta * d_o
    m = m_prop + m_dry
    x = (m_f * (h_f + hf / 2) + m_o * (h_o + ho / 2) + m_dry * h_dry) / m
    JN = (m_f * (3 * r_t**2 + hf**2) / 12 + m_o * (3 * r_t**2 + ho**2) / 12 + JN_dry
          + m_f * (h_f + hf / 2 - x) ** 2 + m_o * (h_o + ho / 2 - x) ** 2 + m_dry * (h_dry - x) ** 2)
    return m, x, JN


def echelles():
    """Grandeurs sans dimension : étage CALLISTO-like contre démonstrateur (params/fusee_params.json)."""
    res = {}
    for nom, m_prop in (("etage_debut_4000kg", 1250.0), ("etage_fin_3753kg", 1003.0)):
        m, x, JN = mci_etage(m_prop)
        l = x - 0.3                       # pivot de cardan à 0,3 m du bas (Carradori, tab. 2.1)
        T, dmax, ddot = 40e3, np.radians(10), np.radians(15)   # T_min ; cardan 10°, 15°/s
        alpha = T * np.sin(dmax) * l / JN
        res[nom] = dict(masse_kg=m, cdg_m=x, bras_cardan_m=l, J_lat_kgm2=JN,
                        Tmin_sur_poids=T / (m * G0), Tmax_sur_poids=100e3 / (m * G0),
                        alpha_max_a_Tmin_rad_s2=alpha,
                        t_attitude_s=1 / np.sqrt(alpha),
                        t_cardan_plein_debattement_s=dmax / ddot,
                        rapport_actionneur_sur_attitude=(dmax / ddot) * np.sqrt(alpha),
                        zero_instable_rad_s=np.sqrt(T * l / JN))
    # Démonstrateur (params/fusee_params.json) au vol stationnaire
    m, l, J, Tmax = 1.293, 0.1415, 0.0322, 25.07
    T, dmax, ddot, retard = m * G0, np.radians(15), 6.347, 0.023
    alpha = T * np.sin(dmax) * l / J
    res["demonstrateur_stationnaire"] = dict(
        masse_kg=m, bras_cardan_m=l, J_lat_kgm2=J, Tmin_sur_poids=0.0, Tmax_sur_poids=Tmax / (m * G0),
        alpha_max_a_Tmin_rad_s2=alpha, t_attitude_s=1 / np.sqrt(alpha),
        t_cardan_plein_debattement_s=dmax / ddot + retard,
        rapport_actionneur_sur_attitude=(dmax / ddot + retard) * np.sqrt(alpha),
        zero_instable_rad_s=np.sqrt(T * l / J))
    return res


def main():
    out = {}
    # 1. Açıkmeşe & Ploen 2007, section V (Mars). Axe 0 = altitude.
    mars = dict(r0=np.array([1500.0, 0.0, 2000.0]), v0=np.array([-75.0, 0.0, 100.0]),
                m_wet=1905.0, isp=225.0,
                # m_dry réel = 1505 kg (400 kg d'ergols), mais le cas publié n'a AUCUNE marge (403,6 kg
                # nécessaires à N = 50 selon beriltatli) : on relâche pour mesurer l'ergol requis.
                m_dry=1305.0,
                rho1=0.3 * 6 * 3100 * np.cos(np.radians(27)),
                rho2=0.8 * 6 * 3100 * np.cos(np.radians(27)),
                g=np.array([-3.7114, 0.0, 0.0]))
    sec5 = dict(cos_inclinaison_moteurs=np.cos(np.radians(27)), glide_deg=4.0, vmax=150.0, poussee_finale_verticale=True)
    for nom, kw in {"sans_contraintes_etat_N50": dict(N=50, cos_inclinaison_moteurs=np.cos(np.radians(27))),
                    "sec5_N50": dict(N=50, **sec5),
                    "sec5_N160": dict(N=160, **sec5)}.items():
        b, _ = balayage(mars, np.arange(60, 101, 2.0), **kw)
        b, _ = affiner(mars, b[0], 2.0, **kw)
        out[f"acikmese_ploen_2007_{nom}"] = dict(tf_s=b[0], ergols_kg=1905.0 - b[1])
        print(f"A&P 2007 {nom:22s} tf = {b[0]:6.2f} s  ergols = {1905.0 - b[1]:7.2f} kg"
              "   (publié : 81 s / 399,5 kg)")

    # 2. Étage CALLISTO-like, cas benchmark Lee & Lee 2023 (UEN : x = altitude).
    etage = dict(r0=np.array([600.0, 50.0, -50.0]), v0=np.array([-60.0, -10.0, 10.0]),
                 m_wet=4000.0, m_dry=2750.0, isp=282.0, rho1=40e3, rho2=100e3,
                 g=np.array([-G0, 0.0, 0.0]))
    for nom, kw in {"libre_N80": dict(N=80),
                    "inclinaison_poussee_20deg_N80": dict(N=80, tilt_deg=20.0),
                    "libre_N160": dict(N=160)}.items():
        b, table = balayage(etage, np.arange(8, 20.01, 0.5), **kw)
        b, _ = affiner(etage, b[0], 0.5, **kw)
        out[f"etage_lee2022_{nom}"] = dict(tf_s=b[0], ergols_kg=4000.0 - b[1],
                                           T_kN=[x / 1e3 for x in b[2]["T"]],
                                           t_s=b[2]["t"])
        print(f"Étage {nom:30s} tf = {b[0]:6.2f} s  ergols = {4000.0 - b[1]:7.2f} kg"
              "   (publié 6 DDL : 12,12 s / 247,40 kg)")
    # Poussée minimale / poids : pas de vol stationnaire possible
    out["etage_Tmin_sur_poids"] = dict(debut=40e3 / (4000 * G0), fin_2750kg=40e3 / (2750 * G0))
    out["echelles"] = echelles()
    for k, v in out["echelles"].items():
        print(k, {a: round(b, 4) for a, b in v.items()})
    d = pathlib.Path(__file__).parent / "resultats_c2"
    d.mkdir(exist_ok=True)
    (d / "verif_convexe.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
