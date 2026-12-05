"""[rl_fidele] Prédiction NOMINALE (médianes a posteriori, sans bruit ni OU ni hystérésis) d'une politique dans env_fidele, à
superposer aux essais : npz (t, alpha, phi, phi_cmd, gaz, gz_esc, P, E, V, dref) par scénario.
  montée : départ en bas, 40 s (t = 0 au début de la pompe, comme le mode « pompe » du banc) ;
  sinus02 / sinus04 / paliers : départ tenu au sommet, t = 0 à la bascule (#BASCULE), consigne comme suivi_analyse.py / CONSIGNES.
Usage (depuis s/, env avec aperçu) : python ../prediction.py politique.npz sortie_prefixe [montee] [suivi]"""
import os, sys; sys.path.insert(0, os.getcwd())
import numpy as np, jax, jax.numpy as jnp
import env_jax as E, evaluation as V, evaluation_suivi as S

NOMINAL = {"=ou_f_s": 0.0, "=ou_l_s": 0.0, "=c_h": 0.0, "=p_perime": 0.0}


def charger(ch):
    z = np.load(ch); W = [(jnp.asarray(z[f"w{i}"]), jnp.asarray(z[f"b{i}"])) for i in range(int(z["n_couches"]))]
    def mlp(o):
        o = o[:, :W[0][0].shape[0]]
        for w, b in W[:-1]: o = jnp.tanh(o @ w + b)
        return jnp.clip(o @ W[-1][0] + W[-1][1], -1, 1)
    return mlp


def derouler(mlp, s0, cfg, n_pas):
    @jax.jit
    def run(s0):
        def pas(s, _):
            cmd = E.action_vers_commande(mlp(E.observer(s)))
            s2, cmd = E.avancer(s, cmd, cfg)
            e, inf = E.energie_pas(s, s2)
            return s2, (s2.x[0], s2.x[2], cmd[:, 0], cmd[:, 1], s2.gz, inf["P"], e, s2.Vmin_pas, s2.dref)
        return jax.lax.scan(pas, s0, None, length=n_pas)[1]
    out = [np.asarray(x)[:, 0] for x in run(s0)]
    a, phi, phc, g, gz, P, e, Vv, dref = out
    t = (np.arange(len(a)) + 1) * E.TS
    return dict(t=t, alpha=a, phi=phi, phi_cmd=phc, gaz=g, gz_esc=gz, P=P, E=np.cumsum(e), V=Vv, dref=dref)


def montee(mlp, T=40.0):
    cfg = E.Config(rando=0.0, bruit=0.0, init="bas", T_ep=1e9, gaz_plafond=0.65, arret_bus=True, poussee_max=0.0)
    s0 = E.appliquer_mult(E.reset(jax.random.PRNGKey(0), 1, cfg), NOMINAL)
    return derouler(mlp, s0, cfg, int(T / E.TS))


def suivi(mlp, rt):
    cfg = S._cfg(0.0, 0.0, 0.65)
    s0 = E.appliquer_mult(V.etat_sommet(jax.random.PRNGKey(0), 1, cfg, G0=0.55), NOMINAL)
    rt = jnp.asarray(rt)
    d0, ap0, vr0 = E.consigne_en(s0.seg, s0.nxt, rt, s0.k, cfg)
    s0 = s0._replace(rt=rt, dref=d0, apercu=ap0, vref=vr0, ap_ok=jnp.ones(1))
    return derouler(mlp, s0, cfg, rt.shape[0] - 60)


def resume(r, k0=None, k1=None):
    d = np.degrees((r["alpha"] - np.pi - r["dref"] + np.pi) % (2 * np.pi) - np.pi)
    sl = slice(k0, k1)
    return dict(rms_deg=float(np.sqrt(np.mean(d[sl] ** 2))), gaz=float(r["gaz"][sl].mean()), P_W=float(r["P"][sl].mean()), V_min=float(r["V"].min()))


if __name__ == "__main__":
    ch, pre = sys.argv[1], sys.argv[2]
    quoi = sys.argv[3:] or ["montee"]
    mlp = charger(ch)
    if "montee" in quoi:
        r = montee(mlp); np.savez(pre + "_montee.npz", t_bascule=0.0, **r)
        dl = np.degrees((r["alpha"] - np.pi + np.pi) % (2 * np.pi) - np.pi); k = np.argmax(np.abs(dl) < 5)
        sel = r["t"] > r["t"][k] + 5
        print(f"{pre} montée nominale : t {r['t'][k]:.2f} s  E {r['E'][k]:.1f} J  tenue gaz {100*r['gaz'][sel].mean():.1f} %  P {r['P'][sel].mean():.2f} W  "
              f"φ moy {np.degrees(r['phi'][sel].mean()):.0f}° sd {np.degrees(r['phi'][sel].std()):.1f}°  V min {r['V'].min():.2f}", flush=True)
    if "suivi" in quoi:
        for nom, rt, k0, k1 in (("sinus02", S.table_sinus(15.0, 0.2), 800, 3300), ("sinus04", S.table_sinus(15.0, 0.4), 800, 3300),
                                ("paliers", S.table_paliers(), 300, 4800)):
            r = suivi(mlp, rt); np.savez(pre + f"_{nom}.npz", t_bascule=0.0, **r)
            print(f"{pre} {nom} nominal : {resume(r, k0, k1)}", flush=True)
