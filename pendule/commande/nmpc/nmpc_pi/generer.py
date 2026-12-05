#!/usr/bin/env python3
"""Génère le solveur NMPC « léger » pour le Pi (code C acados + observateur CasADi + config) — 15/11/2026.

Reprend le problème de ../nmpc/nmpc.py (_ocp, même coût, mêmes contraintes) avec :
  - un horizon court (20-25 nœuds), RK4 à pas réglable dans les nœuds longs (h_rk) ;
  - g_max = 0,65 (plafond du banc) ;
  - le code C seul (pas de compilation ici) : build/<nom>/c_generated_code, compilé ensuite par le Makefile
    pour le PC (tests en simulation) ou sur le Pi (aarch64).
Fichiers produits dans build/<nom>/ : c_generated_code/, F_obs.c (intégrateur exact 10 ms, 20 sous-pas, = observateur
et prédicteur de nmpc.Nmpc), solveur.h (macros vers les noms générés), config.json (gains, grille, réglage).
Usage : python generer.py NOM n_fin n_gros dt_gros [h_rk] [g_max]
"""
import os, sys, json, glob, dataclasses
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
NM = os.path.join(ICI, "..", "nmpc")
sys.path.insert(0, NM); sys.path.insert(0, os.path.join(ICI, "..", "sim"))
import casadi as ca            # noqa: E402
import nmpc as N               # noqa: E402
import modele_casadi as M      # noqa: E402
import pendule as P            # noqa: E402


def generer(nom, n_fin=10, n_gros=15, dt_gros=0.03, h_rk=0.005, g_max=0.65, so=None, **kw):
    """so : options acados du solveur à forcer (qp_solver, hpipm_mode, qp_solver_iter_max, qp_solver_warm_start, …)."""
    r = N.Reglage(nom="pi_" + nom, n_fin=n_fin, n_gros=n_gros, dt_gros=dt_gros, g_max=g_max, **kw)
    p = P.Params()
    ocp = N._ocp(r, p)
    ts = np.r_[np.full(r.n_fin, N.TS), np.full(r.n_gros, r.dt_gros)]
    ocp.solver_options.sim_method_num_steps = np.maximum(1, np.round(ts / h_rk)).astype(int)
    for k_, v_ in (so or {}).items(): setattr(ocp.solver_options, k_, v_)
    rep = os.path.join(ICI, "build", nom); os.makedirs(rep, exist_ok=True)
    ocp.code_gen_options.code_export_directory = os.path.join(rep, "c_generated_code")
    ocp.code_gen_options.json_file = "acados_ocp.json"
    from acados_template import AcadosOcpSolver
    cwd = os.getcwd(); os.chdir(rep)
    try:
        AcadosOcpSolver.generate(ocp, verbose=False)
    finally:
        os.chdir(cwd)
    # nom généré (avec empreinte) : acados_solver_<nom>.h
    h = [f for f in glob.glob(os.path.join(rep, "c_generated_code", "acados_solver_*.h"))]
    h.sort(key=os.path.getmtime); h = os.path.basename(h[-1])
    base = h[len("acados_solver_"):-2]
    with open(os.path.join(rep, "solveur.h"), "w") as f:
        f.write(f'#include "{h}"\n#define S_PREF(x) {base}_##x\n#define S_NP {base.upper()}_NP\n'
                f'typedef {base}_solver_capsule capsule_t;\n')
    # observateur / prédicteur : intégrateur exact (clips du servo), 10 ms en 20 sous-pas
    F = N.M.integrateur(p, N.TS, 20, exact=True)
    _, pous, _ = M._termes(p, True)
    g = ca.SX.sym("g")
    Ft = ca.Function("nmpc_tss", [g], [pous(g, 11.7, 1.0)])
    F2 = ca.Function("nmpc_F_obs", F.sx_in(), F.call(F.sx_in()))
    cg = ca.CodeGenerator("F_obs.c", {"with_header": True})
    cg.add(F2); cg.add(Ft); cg.generate(rep + os.sep)
    # gains (scipy, ici) et réglage → config lue par nmpc_c.py (aussi sur le Pi, sans scipy)
    La = N.gain_kalman(q=(0.0, 0.05, 0.1)); Lp = N.gain_kalman(q=(0.0, 0.5, 0.0))[:2]
    cfg = dict(reglage=dataclasses.asdict(r), nom=nom, N=int(n_fin + n_gros), ts=ts.tolist(), h_rk=h_rk,
               La=La.tolist(), Lp=Lp.tolist(), w02=p.w02, solveur=base, so=so or {})
    json.dump(cfg, open(os.path.join(rep, "config.json"), "w"), indent=1)
    print(nom, "→", base, "N =", n_fin + n_gros, "horizon", r.horizon, "s")
    return rep


if __name__ == "__main__":
    a = sys.argv[1:]
    nom = a[0]
    vals = [int(a[1]), int(a[2]), float(a[3])] if len(a) > 3 else []
    if len(a) > 4: vals.append(float(a[4]))
    if len(a) > 5: vals.append(float(a[5]))
    generer(nom, *vals)
