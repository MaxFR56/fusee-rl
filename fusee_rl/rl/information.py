"""Information et robustesse de la politique amortie (volet I).

1. **Observation enrichie** (`PolitiqueEnrichie`, `MelangeEnrichi`) : aux 28 caractéristiques de E (état estimé,
   observateur de perturbation, tâche) s'ajoutent 4 grandeurs tirées DIRECTEMENT de l'observation et du filtre :
   - hauteur du télémètre brute, corrigée de l'inclinaison (d cos θ, m / 8 ; 0 si invalide) ;
   - drapeau de validité du télémètre (portée, inclinaison < 30°) ;
   - écart-type de la hauteur estimée par le filtre, sqrt(P_zz) (m) : l'incertitude, que le MPC (équivalence certaine)
     ignore ;
   - résidu télémètre − hauteur estimée (m ; 0 si invalide).
   L'expert reste le MPC de D (mêmes étiquettes) : seule l'entrée de l'élève change.
2. **Télémètre MTF-01 réaliste** (`avec_mtf01`) : portée 8 m (fiche, 90 % de réflectivité, 600 lx ; ≈ 5 m en plein
   soleil), bruit sigma = max(4 cm, 2 % de la distance) (fiche : « 4 cm < 2 m, 2 % > 2 m », pris comme 1 sigma).
   Batteries « +T » : la même batterie, télémètre présent (U-capteurs le retire : panne).
3. **Randomisation de domaine calibrée sur le banc** (`plages_banc`) : plages des actionneurs élargies d'après
   `donnees/` (voir docs/apprentissage_v2.md §3), utilisées SEULEMENT pour tirer les épisodes d'entraînement.
"""
import jax
import jax.numpy as jnp
import numpy as np

from .. import dynamique as dy
from ..controle import commun as C
from ..controle import evaluation as Ev
from ..controle import mpc as M
from . import amortissement as A
from . import politique as Pol

N_EXTRA = 4
N_ENTREES_ENR = Pol.N_ENTREES + N_EXTRA

# ------------------------------------------------------------------ télémètre MTF-01 (fiche MicoAir)
MTF01 = dict(portee_telemetre=8.0, bruit_telemetre=0.04, bruit_telemetre_rel=0.02)


def avec_mtf01(sc, portee=None):
    """Scénarios (sortie de tirer_scenarios) avec le télémètre MTF-01 présent et son bruit réaliste."""
    p = dict(sc['p'])
    n = p['masse'].shape[0]
    for k, v in MTF01.items():
        if k == 'portee_telemetre' and portee is not None:
            v = portee
        p[k] = jnp.full((n,), v, jnp.float32)
    return dict(sc, p=p)


def scenarios(key, n, batterie, p_nom, plages):
    """Batteries de E + variantes « <batterie>+T » (MTF-01 présent, bruit réaliste) et « +T5 » (portée 5 m, soleil)."""
    if batterie.endswith('+T5'):
        return avec_mtf01(Ev.tirer_scenarios(key, n, batterie[:-3], p_nom, plages), portee=5.0)
    if batterie.endswith('+T'):
        return avec_mtf01(Ev.tirer_scenarios(key, n, batterie[:-2], p_nom, plages))
    return Ev.tirer_scenarios(key, n, batterie, p_nom, plages)


def indice_batterie(batterie):
    """Indice de graine de test : celui de la batterie de base (mêmes états initiaux et perturbations que E)."""
    return Ev.BATTERIES.index(batterie.split('+')[0])


# ------------------------------------------------------------------ grandeurs supplémentaires de l'observation
def obs_extra(es, z, p_nom):
    """(4,) à partir de l'état du filtre (après la mise à jour) et de l'observation z (env.OBS_NOMS)."""
    R = dy.quat_rot(z[6:10])
    ok = (z[18] > 0.5).astype(jnp.float32)
    h_tele = z[17] * R[2, 2]
    sz = jnp.sqrt(jnp.maximum(es.P[2, 2], 0.0))
    res = ok * (h_tele - es.s[2])
    return jnp.array([ok * h_tele / 8.0, ok, jnp.clip(sz, 0.0, 5.0), jnp.clip(res, -3.0, 3.0)])


class PolitiqueEnrichie(Pol.Politique):
    """Politique amortie à observation enrichie (32 entrées). À simuler avec Ev.simuler(..., obs_extra=obs_extra)."""
    nom = 'politique enrichie'

    def commande(self, etat, xh, Vb):
        p = self.p
        s = M.etat_modele(xh, p)
        f = jnp.concatenate([Pol.caracteristiques(s, etat['dacc'], Vb, p), etat['obs_extra']])
        y = Pol.appliquer(self.params, f)
        return Pol.sortie_vers_commande(y, p, 0.95 * C.poussee_max(p, Vb)), f


class MelangeEnrichi(A.Melange):
    """Comme A.Melange (expert MPC identique), mais l'élève et l'enregistrement utilisent les 32 entrées."""

    def init(self, xh, Vb, mode=1, p_ref=None):
        e = super().init(xh, Vb, mode, p_ref)
        e.update(f=jnp.zeros(N_ENTREES_ENR))
        return e

    def rapide(self, etat, xh, Vb, t, j=0):
        p, mpc = self.p, self.mpc
        s = M.etat_modele(xh, p)
        f_ = j / mpc.n_lent
        xb = (1 - f_) * etat['X'][0] + f_ * etat['X'][1]
        s_r = s.at[6:10].set(s[6:10] * jnp.sign(jnp.dot(s[6:10], xb[6:10]) + 1e-9))
        Tmax = 0.95 * C.poussee_max(p, Vb)
        lo, hi = mpc.bornes(Tmax)
        du = etat['K'][0] @ (s_r - xb) if mpc.retour_etat else jnp.zeros(M.NC)
        c_mpc = jnp.clip(etat['U'][0] + du, lo, hi)[0:3]
        f = jnp.concatenate([Pol.caracteristiques(s, etat['dacc'], Vb, p), etat['obs_extra']])
        c = Pol.sortie_vers_commande(Pol.appliquer(self.params, f), p, Tmax) if self.eleve else c_mpc
        k1, k2 = jax.random.split(etat['cle'])
        a = self.dt_ctrl / self.tau_bruit
        ou = etat['ou'] * (1 - a) + jnp.sqrt(2 * a) * jax.random.normal(k2, (3,))
        mg = p['masse'] * p['gravite']
        echelle = jnp.array([p['cardan_course_cmd'], p['cardan_course_cmd'], mg])
        c = jnp.clip(c + self.bruit * echelle * ou, lo[0:3], hi[0:3])
        etat = dict(etat, cle=k1, ou=ou, f=f, y=Pol.commande_vers_sortie(c_mpc, p))
        return Pol.appliquer_commande(p, etat, xh, Vb, c, self.dt_ctrl)


def collecter(ctrl, scen, p_nom, plages, enrichi, pas=2, morceaux=2):
    """Comme A.collecter, par morceaux (même nombre d'épisodes, mémoire bornée à 6 Go)."""
    n_entrees = N_ENTREES_ENR if enrichi else Pol.N_ENTREES
    n = scen['pos'].shape[0]
    bornes = np.linspace(0, n, morceaux + 1).astype(int)
    Fs, Ys, ms = [], [], []
    for a, b in zip(bornes[:-1], bornes[1:]):
        sc = jax.tree_util.tree_map(lambda x: x[a:b], scen)
        m, tr = Ev.simuler(ctrl, sc, p_nom, plages, enregistrer=A.enregistrer, pas_trace=pas,
                           obs_extra=obs_extra if enrichi else None)
        act = tr['actif'].reshape(-1)
        F = tr['f'].reshape(-1, n_entrees)[act]
        Y = tr['y'].reshape(-1, Pol.N_SORTIES)[act]
        del tr
        ok = np.all(np.isfinite(F), 1) & np.all(np.isfinite(Y), 1)
        Fs.append(F[ok].astype(np.float32))
        Ys.append(Y[ok].astype(np.float32))
        ms.append(m)
    m = jax.tree_util.tree_map(lambda *x: np.concatenate(x), *ms)
    return np.concatenate(Fs), np.concatenate(Ys), m


def politique(p, params, enrichi, nom=None):
    return PolitiqueEnrichie(p, params, nom=nom) if enrichi else Pol.Politique(p, params, nom=nom)


def simuler(ctrl, scen, p_nom, plages, **kw):
    """Ev.simuler, avec le crochet obs_extra si le contrôleur est enrichi."""
    enr = isinstance(ctrl, (PolitiqueEnrichie, MelangeEnrichi))
    return Ev.simuler(ctrl, scen, p_nom, plages, obs_extra=obs_extra if enr else None, **kw)


# ------------------------------------------------------------------ randomisation de domaine calibrée sur le banc
# Plages (min, max) fixées le 22/11/2026 AVANT toute évaluation sur U-*, à partir de donnees/ seulement.
PLAGES_BANC = {
    # τ moteur : transitions de POUSSÉE du moteur en cage (230 transitions, 26/10), 5e-95e centiles 17,7-54,5 ms
    'tau_moteur': (0.017, 0.055),
    # retard moteur : régime (41 échelons, 29/10) 5e centile 1,3 ms ; poussée t_d 75e centile 40,7 ms moins le
    # retard du filtre de la jauge NAU7802 (8-15 ms, donnees/README) -> 26-33 ms
    'retard_moteur': (0.002, 0.030),
    # retard servo : 13 ms (sim_fidele) et 17 ms (ajustement) commande -> tête ; 23 ms décision -> tête en boucle
    # fermée, + une période de lecture (4,5 ms) et de bus (≈ 8 ms) de marge -> 35 ms
    'servo_retard': (0.008, 0.035),
    # vitesse max du cardan : borne basse de V x 0,81 (ST3025 mesuré en charge 9,4 rad/s / fiche 11,6 rad/s)
    'servo_vitesse_max': (0.81 * 4.5590504972632315, 7.933314781792408),
    # k_T : rms 4,5 % autour de l'ajustement, cage -1 à -3,6 %, DShot +3-4 % par rapport au PWM -> ±12 % (V : ±8 %)
    'kT_haut': (0.88 * 1.57e-06, 1.12 * 1.57e-06),
}


def plages_banc(plages):
    """Plages de V, élargies pour les seuls paramètres d'actionneurs identifiés au banc (union avec V)."""
    q = dict(plages)
    for k, (lo, hi) in PLAGES_BANC.items():
        lo0, hi0 = plages.get(k, (lo, hi))
        q[k] = (min(lo, lo0), max(hi, hi0))
    return q


# ------------------------------------------------------------------ entraînement à mémoire bornée
def entrainer(params, F, Y, epochs=20, lr=1e-3, lot=4096, graine=0, poids=(1.0, 1.0, 1.0), delta=0.1, verbeux=True):
    """Même calcul que amortissement.entrainer (Huber, Adam + cosinus, mêmes mini-lots et même suite aléatoire), mais
    F et Y sont passés en ARGUMENTS de la fonction compilée au lieu d'être capturés : capturés, ils sont copiés dans
    l'exécutable comme constantes à chaque appel, et la mémoire de l'hôte croît avec chaque itération DAgger (cause
    des arrêts à 6 Go du volet information et de la limite à 5 itérations de G)."""
    import optax
    F = jnp.asarray(F, jnp.float32)
    Y = jnp.asarray(Y, jnp.float32)
    n = F.shape[0]
    n_lots = max(n // lot, 1)
    w = jnp.asarray(poids)
    sched = optax.cosine_decay_schedule(lr, epochs * n_lots, alpha=0.05)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
    couches = params['couches']
    st = opt.init(couches)
    mu, sig = params['mu'], params['sigma']

    def perte(c, f, y):
        pred = Pol.mlp(c, (f - mu) / sig)
        return jnp.mean(jnp.sum(w * optax.huber_loss(pred, y, delta=delta), -1)) / delta

    @jax.jit
    def epoque(c, st, k, F, Y):
        perm = jax.random.permutation(k, n)[:n_lots * lot].reshape(n_lots, lot)

        def pas(car, idx):
            c, st = car
            l, g = jax.value_and_grad(perte)(c, F[idx], Y[idx])
            u, st = opt.update(g, st, c)
            return (optax.apply_updates(c, u), st), l
        (c, st), ls = jax.lax.scan(pas, (c, st), perm)
        return c, st, ls.mean()

    hist = []
    k = jax.random.PRNGKey(graine)
    for ep in range(epochs):
        k, kk = jax.random.split(k)
        couches, st, l = epoque(couches, st, kk, F, Y)
        hist.append(float(l))
        if verbeux and (ep % 5 == 0 or ep == epochs - 1):
            print('   époque %3d  perte %.5f' % (ep, hist[-1]), flush=True)
    return dict(params, couches=couches), hist
