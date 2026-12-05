"""PPO en JAX pur (style purejaxrl) sur l'environnement du banc (env_jax.py) : des milliers d'environnements en parallèle
sur la 5090. Politique globale (montée + tenue + rattrapage après poussée), acteur MLP 2×64.

Usage : python train_ppo.py NOM [--pas 3e9] [--envs 8192] [--consigne] [--poussee 3.0] [--depart CHEMIN.npz]
Sorties : resultats/NOM/ (params_*.npz, journal.json).
"""
import argparse, json, os, time, pickle
import jax
import jax.numpy as jnp
import numpy as np
import optax
import env_jax as E
import reseau as R
import evaluation as V

ap = argparse.ArgumentParser()
ap.add_argument("nom")
ap.add_argument("--pas", type=float, default=3e9)
ap.add_argument("--envs", type=int, default=8192)
ap.add_argument("--n_pas", type=int, default=128)          # longueur des déroulés par mise à jour
ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--minibatchs", type=int, default=8)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--gamma", type=float, default=0.995)
ap.add_argument("--lam", type=float, default=0.95)
ap.add_argument("--clip", type=float, default=0.2)
ap.add_argument("--ent", type=float, default=0.0)
ap.add_argument("--poussee", type=float, default=3.0)       # N·m maxi des poussées aléatoires
ap.add_argument("--consigne", action="store_true")
ap.add_argument("--lam_gaz", type=float, default=0.05)
ap.add_argument("--lam_du", type=float, default=0.02)
ap.add_argument("--l_top", type=float, default=0.05)
ap.add_argument("--lam_dg", type=float, default=0.0)
ap.add_argument("--depart", default=None)                   # reprendre des paramètres (pickle)
ap.add_argument("--graine", type=int, default=0)
ap.add_argument("--log_std", type=float, default=None)    # réinitialiser l'exploration au départ
ap.add_argument("--chunk", type=int, default=25)            # mises à jour par appel compilé
a = ap.parse_args()

SORTIE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultats", a.nom)
os.makedirs(SORTIE, exist_ok=True)
cfg = E.Config(poussee_max=a.poussee, consigne=a.consigne, lam_gaz=a.lam_gaz, lam_du=a.lam_du, l_top=a.l_top, lam_dg=a.lam_dg)
NE, NS = a.envs, a.n_pas
N_UPD = int(a.pas // (NE * NS))
MB = NE * NS // a.minibatchs
K_EP = int(round(cfg.T_ep / E.TS))

sched = optax.linear_schedule(a.lr, a.lr * 0.1, N_UPD * a.epochs * a.minibatchs)
opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(sched, eps=1e-5))


def logp_gauss(mu, log_std, x):
    return jnp.sum(-0.5 * ((x - mu) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * np.log(2 * np.pi), -1)


def init(key):
    kp, ke, kk = jax.random.split(key, 3)
    params = R.init_reseau(kp, E.OBS_DIM, E.ACT_DIM)
    if a.depart:
        params = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(a.depart, "rb")))
        if a.log_std is not None:
            params["log_std"] = jnp.full(E.ACT_DIM, a.log_std)
    s = E.reset(ke, NE, cfg)
    s = s._replace(k=jax.random.randint(kk, (NE,), 0, K_EP))       # épisodes désynchronisés
    return params, opt.init(params), s, E.observer(s)


def mise_a_jour(runner, _):
    params, opt_state, s, obs, key = runner

    def pas(car, _):
        s, obs, key = car
        key, ka = jax.random.split(key)
        mu = R.acteur(params, obs); v = R.critique(params, obs)
        act = mu + jnp.exp(params["log_std"]) * jax.random.normal(ka, mu.shape)
        lp = logp_gauss(mu, params["log_std"], act)
        s, obs2, r, fini, inf = E.pas_env(s, act, cfg)
        return (s, obs2, key), (obs, act, lp, v, r, fini, inf["haut"], inf["arret"], inf["gaz"])

    (s, obs, key), (o, act, lp, v, r, fini, haut, arret, gaz) = jax.lax.scan(pas, (s, obs, key), None, length=NS)
    v_fin = R.critique(params, obs)

    def gae(car, x):
        avantage, v_suiv = car
        r_, v_, f_ = x
        delta = r_ + a.gamma * v_suiv * (1 - f_) - v_
        avantage = delta + a.gamma * a.lam * (1 - f_) * avantage
        return (avantage, v_), avantage
    _, adv = jax.lax.scan(gae, (jnp.zeros(NE), v_fin), (r, v, fini.astype(jnp.float32)), reverse=True)
    ret = adv + v

    def perte(p, o, act, lp_old, adv, ret):
        mu = R.acteur(p, o); val = R.critique(p, o)
        lp = logp_gauss(mu, p["log_std"], act)
        ratio = jnp.exp(lp - lp_old)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        pa = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - a.clip, 1 + a.clip) * adv).mean()
        pv = 0.5 * ((val - ret) ** 2).mean()
        ent = jnp.sum(p["log_std"] + 0.5 * np.log(2 * np.pi * np.e))
        return pa + 0.5 * pv - a.ent * ent, (pa, pv)

    def epoch(car, _):
        params, opt_state, key = car
        key, kp = jax.random.split(key)
        perm = jax.random.permutation(kp, NE * NS)
        donnees = [x.reshape((NE * NS,) + x.shape[2:])[perm].reshape((a.minibatchs, MB) + x.shape[2:])
                   for x in (o, act, lp, adv, ret)]
        def mb(car, d):
            params, opt_state = car
            (l, aux), g = jax.value_and_grad(perte, has_aux=True)(params, *d)
            upd, opt_state = opt.update(g, opt_state, params)
            return (optax.apply_updates(params, upd), opt_state), aux
        (params, opt_state), aux = jax.lax.scan(mb, (params, opt_state), donnees)
        return (params, opt_state, key), aux

    (params, opt_state, key), aux = jax.lax.scan(epoch, (params, opt_state, key), None, length=a.epochs)
    met = dict(r=r.mean(), haut=haut.mean(), arret=arret.sum() / fini.sum().clip(1), gaz=gaz.mean(),
               pv=aux[1].mean(), std=jnp.exp(params["log_std"]).mean())
    return (params, opt_state, s, obs, key), met


@jax.jit
def bloc(runner):
    return jax.lax.scan(mise_a_jour, runner, None, length=a.chunk)


if __name__ == "__main__":
    key = jax.random.PRNGKey(a.graine)
    params, opt_state, s, obs = init(key)
    runner = (params, opt_state, s, obs, jax.random.fold_in(key, 1))
    journal = dict(args=vars(a), cfg=str(cfg), courbe=[], evals=[])
    t0 = time.time(); n_fait = 0; meilleur = -1
    print(f"{N_UPD} mises à jour de {NE}×{NS} = {NE*NS} pas ; {N_UPD*NE*NS/1e9:.2f} G pas", flush=True)
    for i in range(0, N_UPD, a.chunk):
        runner, met = bloc(runner)
        met = {k: np.asarray(v) for k, v in met.items()}
        n_fait += a.chunk * NE * NS
        dt = time.time() - t0
        for j in range(a.chunk):
            journal["courbe"].append(dict(pas=n_fait - (a.chunk - 1 - j) * NE * NS, t=dt,
                                          **{k: float(v[j]) for k, v in met.items()}))
        c = journal["courbe"][-1]
        print(f"{n_fait/1e9:6.2f} G pas  {dt:6.0f} s  {n_fait/dt/1e6:5.1f} M pas/s  r {c['r']:.4f}  haut {c['haut']:.3f}  "
              f"arrêts/ép {c['arret']:.3f}  gaz {c['gaz']:.2f}  std {c['std']:.2f}", flush=True)
        if (i // a.chunk) % 8 == 7 or i + a.chunk >= N_UPD:
            pa = jax.device_get(runner[0])
            ctrl = V.ctrl_politique({"acteur": pa["acteur"]})
            em, _ = V.scen_montee(ctrl, n=1024)
            ep, _ = V.scen_poussee(ctrl, amps=np.array([0.0, 1.0, 2.0, 3.0, 4.0]), n_par=256)
            ev = dict(pas=n_fait, montee=em, poussee=dict(rattrape=ep["rattrape"], sans_sortie=ep["sans_sortie"]))
            if a.consigne:
                ec, _ = V.scen_consigne(ctrl, n=512); ev["consigne"] = ec
            journal["evals"].append(ev)
            print("   éval :", json.dumps(ev), flush=True)
            note = em["reussite"] + 0.5 * np.mean(ep["rattrape"]) + 0.5 * np.mean(ep["sans_sortie"])
            pickle.dump(pa, open(os.path.join(SORTIE, f"params_{n_fait//1000000:06d}M.pkl"), "wb"))
            if note >= meilleur:
                meilleur = note
                pickle.dump(pa, open(os.path.join(SORTIE, "params_meilleur.pkl"), "wb"))
            pickle.dump(pa, open(os.path.join(SORTIE, "params_dernier.pkl"), "wb"))
        json.dump(journal, open(os.path.join(SORTIE, "journal.json"), "w"))
    print(f"fini en {time.time()-t0:.0f} s", flush=True)
