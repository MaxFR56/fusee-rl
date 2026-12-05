"""PPO en JAX pur sur GPU (style purejaxrl, repris du pendule `rl_jax/train_ppo.py`) pour la politique d'atterrissage.

- Acteur : même MLP que la politique amortie (gaussienne, écart-type appris) ; entrées normalisées par les statistiques
  de la politique amortie (figées) ; peut partir de la politique amortie (affinage).
- Critique asymétrique (entraînement seulement) : caractéristiques + état vrai, vent, paramètres tirés (env_rl.privilegie).
- Régularisation vers la politique amortie (affinage) : λ_KL · KL(N(μ_θ, σ_ref) ‖ N(μ_BC, σ_ref)) = λ_KL ‖μ_θ − μ_BC‖² / (2 σ_ref²),
  comme pour le pendule (empêche l'oubli de ce que l'expert savait faire tant que le critique est mauvais).
- Milliers d'environnements vmappés, réinitialisation automatique (tirages de la batterie V).
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import env_rl as R
from . import politique as Pol


class Config(NamedTuple):
    n_env: int = 4096
    n_pas: int = 128
    epochs: int = 4
    minibatchs: int = 8
    lr: float = 1e-4
    lr_critique: float = 3e-4
    gamma: float = 0.995
    lam: float = 0.95
    clip: float = 0.2
    ent: float = 0.0
    lam_kl: float = 1.0
    sigma_ref: float = 0.1
    log_std0: float = -2.3
    cache_v: tuple = (256, 256)
    recompense: R.Recompense = R.Recompense()


def logp(mu, log_std, x):
    return jnp.sum(-0.5 * ((x - mu) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * np.log(2 * np.pi), -1)


def init_params(key, pp_depart, cfg: Config):
    """pp_depart : politique (dict couches, mu, sigma), amortie ou initialisée au hasard."""
    n_in = Pol.N_ENTREES + R.N_PRIV
    critique = Pol.init_mlp(key, cfg.cache_v, n_in=n_in, n_out=1, gain_sortie=1.0)
    return dict(acteur=pp_depart['couches'], critique=critique, log_std=jnp.full(Pol.N_SORTIES, cfg.log_std0))


def creer(p_nom, plages, pp_depart, cfg: Config, bc=None):
    """Renvoie (init(key, prm) -> runner, bloc(runner, n) -> (runner, métriques), opt). bc : politique de référence pour le KL."""
    mu_n, sig_n = pp_depart['mu'], pp_depart['sigma']
    ref = bc['couches'] if bc is not None else None
    NE, NS = cfg.n_env, cfg.n_pas
    MB = NE * NS // cfg.minibatchs
    opt = optax.multi_transform(
        dict(a=optax.chain(optax.clip_by_global_norm(0.5), optax.adam(cfg.lr, eps=1e-5)),
             c=optax.chain(optax.clip_by_global_norm(0.5), optax.adam(cfg.lr_critique, eps=1e-5))),
        lambda prm: dict(acteur='a', critique='c', log_std='a'))

    def acteur(prm, o):
        return Pol.mlp(prm['acteur'], (o - mu_n) / sig_n)

    def critique(prm, o, pv):
        return Pol.mlp(prm['critique'], jnp.concatenate([(o - mu_n) / sig_n, pv], -1))[..., 0]

    v_obs = jax.vmap(lambda s: R.observer(s, p_nom))
    v_priv = jax.vmap(lambda s: R.privilegie(s, p_nom))
    v_pas = jax.vmap(lambda s, y, k: R.pas_auto(s, y, k, p_nom, plages, cfg.recompense))
    v_reset = jax.vmap(lambda k: R.reinitialiser(k, p_nom, plages))

    def init(key, prm):
        k1, k2 = jax.random.split(key)
        s = v_reset(jax.random.split(k1, NE))
        # désynchronisation : chaque environnement avance d'un nombre aléatoire de pas sous la politique moyenne
        return (prm, opt.init(prm), s, k2)

    def mise_a_jour(runner, _):
        prm, ost, s, key = runner

        def un_pas(car, _):
            s, key = car
            key, ka, kr = jax.random.split(key, 3)
            o = v_obs(s)
            pv = v_priv(s)
            mu = acteur(prm, o)
            act = mu + jnp.exp(prm['log_std']) * jax.random.normal(ka, mu.shape)
            lp = logp(mu, prm['log_std'], act)
            v = critique(prm, o, pv)
            s2, r, fini, inf = v_pas(s, act, jax.random.split(kr, NE))
            return (s2, key), (o, pv, act, lp, v, r, fini, inf['succes_contact'], inf['fin'])

        (s, key), (o, pv, act, lp, v, r, fini, succ, fin) = jax.lax.scan(un_pas, (s, key), None, length=NS)
        v_fin = critique(prm, v_obs(s), v_priv(s))

        def gae(car, x):
            av, v_s = car
            r_, v_, f_ = x
            d = r_ + cfg.gamma * v_s * (1 - f_) - v_
            av = d + cfg.gamma * cfg.lam * (1 - f_) * av
            return (av, v_), av
        _, adv = jax.lax.scan(gae, (jnp.zeros(NE), v_fin), (r, v, fini.astype(jnp.float32)), reverse=True)
        ret = adv + v

        def perte(prm, o, pv, act, lp_old, adv, ret):
            mu = acteur(prm, o)
            val = critique(prm, o, pv)
            lp_ = logp(mu, prm['log_std'], act)
            ratio = jnp.exp(lp_ - lp_old)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            pa = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv).mean()
            pv_ = 0.5 * ((val - ret) ** 2).mean()
            ent = jnp.sum(prm['log_std'])
            kl = 0.0
            if ref is not None:
                mu_bc = jax.lax.stop_gradient(Pol.mlp(ref, (o - mu_n) / sig_n))
                kl = jnp.mean(jnp.sum((mu - mu_bc) ** 2, -1)) / (2 * cfg.sigma_ref ** 2)
            return pa + 0.5 * pv_ - cfg.ent * ent + cfg.lam_kl * kl, (pa, pv_, kl)

        def epoque(car, _):
            prm, ost, key = car
            key, kp = jax.random.split(key)
            perm = jax.random.permutation(kp, NE * NS)
            dd = [x.reshape((NE * NS,) + x.shape[2:])[perm].reshape((cfg.minibatchs, MB) + x.shape[2:])
                  for x in (o, pv, act, lp, adv, ret)]

            def mb(car, d):
                prm, ost = car
                (l, aux), g = jax.value_and_grad(perte, has_aux=True)(prm, *d)
                u, ost = opt.update(g, ost, prm)
                return (optax.apply_updates(prm, u), ost), aux
            (prm, ost), aux = jax.lax.scan(mb, (prm, ost), dd)
            return (prm, ost, key), aux

        (prm, ost, key), aux = jax.lax.scan(epoque, (prm, ost, key), None, length=cfg.epochs)
        met = dict(r=r.mean(), succes_par_fin=succ.sum() / jnp.maximum(fin.sum(), 1), n_fin=fin.sum(),
                   pv=aux[1].mean(), kl=aux[2].mean(), std=jnp.exp(prm['log_std']).mean())
        return (prm, ost, s, key), met

    def bloc(runner, n):
        return jax.lax.scan(mise_a_jour, runner, None, length=n)

    return init, jax.jit(bloc, static_argnums=1), opt


def politique_moyenne(prm, pp_depart):
    return dict(couches=prm['acteur'], mu=pp_depart['mu'], sigma=pp_depart['sigma'])
