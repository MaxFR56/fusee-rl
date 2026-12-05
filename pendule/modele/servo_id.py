"""Identification du servo sur les journaux à forte excitation de tête (LQR tête seule du 15/11 après-midi + politiques RL).
Rejeu : φ_cmd (#L) → servo simulé (modèle env_jax.acc_servo + retard total + zone morte optionnelle) → comparé à φ mesuré (#S/#L).
Recherche aléatoire vectorisée sur GPU (vmap sur les jeux de paramètres, scan sur le temps)."""
import os, sys, json, numpy as np
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax, jax.numpy as jnp
import journaux as J
H, NS = 0.0005, 20
QP = 2 * np.pi / 4096
NOM = dict(ws=139.574, g=198.522, b=168.732, A=1573.42, Ai=386.52, F=69.97, eps=0.0053, nd=39.0, db=0.0)

def donnees(noms, tmax=None):
    U, Y = [], []
    for n in noms:
        d = J.lire(n); L = d["L"]
        u = L[:, 6]; y = L[:, 3]
        if tmax: u, y = u[:int(tmax / 0.01)], y[:int(tmax / 0.01)]
        U.append(u); Y.append(y)
    n = max(len(u) for u in U)
    Um = np.zeros((len(U), n)); Ym = np.zeros((len(U), n)); M = np.zeros((len(U), n))
    for i, (u, y) in enumerate(zip(U, Y)):
        Um[i, :len(u)] = u; Ym[i, :len(u)] = y; M[i, :len(u)] = 1; M[i, len(u):] = 0
        Um[i, len(u):] = u[-1]
    return jnp.asarray(Um, jnp.float32), jnp.asarray(Ym, jnp.float32), jnp.asarray(M, jnp.float32)

def acc(p, phi, w, c):
    u = jnp.clip(p["ws"] ** 2 * (c - phi) - p["g"] * w, -p["A"], p["A"])
    return jnp.clip(u - p["b"] * w, -p["Ai"], p["Ai"]) - p["F"] * jnp.tanh(w / p["eps"])

def simuler(p, u, y0):
    """u (T,) commandes par tick ; retard total nd sous-pas (entier 20-80) ; zone morte db (rad) : la consigne interne ne suit
    la commande que si l'écart dépasse db. Retourne φ simulé à chaque tick (T,)."""
    T = u.shape[0]
    nd = jnp.round(p["nd"]).astype(jnp.int32)
    # commande vue au sous-pas j du tick k : u[k − ceil((nd − j)/20)] → on étale u en sous-pas puis on décale
    us = jnp.repeat(u, NS)
    idx = jnp.clip(jnp.arange(T * NS) - nd, 0, T * NS - 1)
    us = us[idx]
    def corps(c, cmd):
        phi, w, ci = c
        ci = jnp.where(jnp.abs(cmd - ci) > p["db"], cmd - jnp.sign(cmd - ci) * p["db"], ci)
        ww = acc(p, phi, w, ci); w = w + H * ww; phi = phi + H * w
        return (phi, w, ci), phi
    _, ph = jax.lax.scan(corps, (y0, 0.0, y0), us)
    return ph[::NS]

@jax.jit
def erreur(P, U, Y, M):
    def un(p):
        def par_journal(u, y, m):
            ph = simuler(p, u, y[0])
            e = (jnp.round(ph / QP) * QP - y) * m
            return jnp.sum(e ** 2), jnp.sum(m)
        s, n = jax.vmap(par_journal)(U, Y, M)
        return jnp.sqrt(s.sum() / n.sum()), jnp.sqrt(s / n)
    return jax.vmap(un)(P)

def tirer(key, n, centre, ech):
    ks = jax.random.split(key, len(centre))
    out = {}
    for i, (k, v) in enumerate(centre.items()):
        s = ech.get(k, 0.0)
        if k in ("nd", "db"):
            out[k] = jnp.clip(v + s * jax.random.normal(ks[i], (n,)), 0.0, None)
        else:
            out[k] = v * jnp.exp(s * jax.random.normal(ks[i], (n,)))
    return out

if __name__ == "__main__":
    APP = ["tete2_hyb", "tete2_pure", "pf", "pf_sure", "suivi_s04", "nmpc_montee"]
    VAL = ["tete2_pure2", "pf2", "pf_sure2", "suivi_rob_s04", "nmpc_montee2"]
    U, Y, M = donnees(APP); Uv, Yv, Mv = donnees(VAL)
    Pn = {k: jnp.array([v], jnp.float32) for k, v in NOM.items()}
    e0, ej = erreur(Pn, U, Y, M); ev0, evj = erreur(Pn, Uv, Yv, Mv)
    print("nominal : app %.3f° (%s) | val %.3f° (%s)" % (np.degrees(e0[0]), np.round(np.degrees(ej[0]), 2), np.degrees(ev0[0]), np.round(np.degrees(evj[0]), 2)), flush=True)
    centre = dict(NOM); ech = dict(ws=0.3, g=0.4, b=0.4, A=0.4, Ai=0.4, F=0.5, eps=0.0, nd=8.0, db=0.002)
    key = jax.random.PRNGKey(0); best = None
    for it in range(12):
        key, k = jax.random.split(key)
        P = tirer(k, 1024, centre, ech)
        P = {kk: v.at[0].set(centre[kk]) for kk, v in P.items()}
        e, _ = erreur(P, U, Y, M); e = np.asarray(e)
        i = int(np.argmin(e))
        centre = {kk: float(v[i]) for kk, v in P.items()}
        ech = {kk: v * 0.8 for kk, v in ech.items()}
        print("it %d : %.3f°  %s" % (it, np.degrees(e[i]), {k: round(v, 4) for k, v in centre.items()}), flush=True)
    Pb = {k: jnp.array([v], jnp.float32) for k, v in centre.items()}
    e1, ej1 = erreur(Pb, U, Y, M); ev1, evj1 = erreur(Pb, Uv, Yv, Mv)
    print("recalé : app %.3f° (%s) | val %.3f° (%s)" % (np.degrees(e1[0]), np.round(np.degrees(ej1[0]), 2), np.degrees(ev1[0]), np.round(np.degrees(evj1[0]), 2)))
    # variante sans zone morte
    json.dump(dict(nominal=NOM, recale=centre, err_nom_app=float(np.degrees(e0[0])), err_nom_val=float(np.degrees(ev0[0])),
                   err_app=float(np.degrees(e1[0])), err_val=float(np.degrees(ev1[0])), app=APP, val=VAL,
                   err_val_journaux=dict(zip(VAL, np.degrees(np.asarray(evj1[0])).tolist())),
                   err_val_journaux_nom=dict(zip(VAL, np.degrees(np.asarray(evj[0])).tolist()))),
              open("resultats/servo_id.json", "w"), indent=1)
