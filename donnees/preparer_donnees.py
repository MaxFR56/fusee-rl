# -*- coding: utf-8 -*-
"""Préparation (une fois) des données publiées dans donnees/ à partir des fichiers bruts du banc.

Les fichiers bruts ne sont pas dans ce dépôt (journaux de plusieurs Mo du projet « pendule inversé à
poussée vectorielle » de l'auteur). Ce script documente exactement la transformation :

  python donnees/preparer_donnees.py --moteur <dossier des CSV du banc moteur> --pendule <dossier des .log du pendule>

- moteur : les CSV du banc de poussée sont recopiés tels quels (compressés en .csv.gz) ;
- servo / pendule : les journaux texte de l'ESP32 (lignes « t_hôte #X,... ») sont réduits à des CSV
  à 100 Hz, horodatés par l'horloge µs de l'ESP32 (voir README.md pour les colonnes).
"""
import argparse, gzip, os, shutil
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
QA = 2 * np.pi / 2400          # codeur du bras : 2400 pas/tour
QP = 2 * np.pi / 4096          # servo : 4096 pas/tour
PHI0 = 2112.65                 # pas du servo pour lesquels la tête est alignée avec le bras (étalonnage du 14/11)
POS_MIN, POS_MAX = 925, 3180   # bornes de consigne du firmware

MOTEUR = ["20261028_172846_dshot_tlm_escalier_5-100pc", "20261029_082941_dshot_tlm_echelons"]
MOTEUR_PETITS = {"paliers_21-10.csv": "paliers_pwm_2026-10-21.csv",
                 "jauge-etalonnage-2026-10-20.csv": "jauge_etalonnage_2026-10-20.csv",
                 "modele-dynamique-repetitions-cage-P2d-2026-10-26.csv": "ref_transitions_cage_2026-10-26.csv",
                 "modele-dynamique-toutes-transitions-2026-10-21-26.csv": "ref_transitions_moyennes_2026-10-21-26.csv"}
SERVO = "20261114_145841_aleatoire_G"
PENDULE = ["20261114_145306_poussee_E", "20261114_215656_pol50", "20261115_115045_nmpc_poussees"]


def phi_de_pas(pos):
    """Angle de la tête par rapport au bras (rad), convention du pendule : φ = −(pos − PHI0)·2π/4096."""
    return -(np.asarray(pos, float) - PHI0) * QP


def lire_log(f):
    """Lignes #A (consignes v<pos>), #S (servo 100 Hz), #C (codeur 500 Hz), #L (décision 100 Hz).
    Temps = horloge µs de l'ESP32 (déroulée sur 2^32)."""
    A, S, C, L = [], [], [], []
    pas_der = None
    for ln in open(f, errors="replace"):
        sp = ln.split(" ", 1)
        if len(sp) < 2:
            continue
        x = sp[1].strip()
        try:
            if x.startswith("#A,"):
                c = x.split(",", 2)
                if c[2].startswith("v") and c[2][1:].lstrip("-").isdigit():
                    A.append((int(c[1]), min(POS_MAX, max(POS_MIN, int(c[2][1:])))))
            elif x.startswith("#S,"):
                c = x.split(","); S.append((int(c[1]), int(c[2])))
            elif x.startswith("#C,"):
                c = x.split(","); C.append((int(c[1]), int(c[2]), int(c[3]), float(c[4]))); pas_der = int(c[2])
            elif x.startswith("#L,") and pas_der is not None:
                c = x.split(","); L.append((pas_der, float(c[2])))   # dernier pas du codeur lu avant la décision, α du firmware
        except (ValueError, IndexError):
            pass
    A, S, C = np.array(A, float), np.array(S, float), np.array(C, float)
    # déroulement commun de l'horloge 32 bits : on déroule chaque flux puis on recale sur la même origine
    def der(u):
        return np.unwrap(u, period=2 ** 32)
    A[:, 0], S[:, 0], C[:, 0] = der(A[:, 0]), der(S[:, 0]), der(C[:, 0])
    t0 = S[0, 0]
    for M in (A, S, C):
        M[:, 0] = (M[:, 0] - t0) * 1e-6
    return A, S, C, np.array(L, float) if L else None


def ecrire(chemin, entete, cols, M, fmt):
    with gzip.open(chemin, "wt", compresslevel=9) if chemin.endswith(".gz") else open(chemin, "w") as fo:
        for e in entete:
            fo.write("# " + e + "\n")
        fo.write(",".join(cols) + "\n")
        np.savetxt(fo, M, delimiter=",", fmt=fmt)


def consigne_tenue(tA, pA, t):
    """Dernière consigne envoyée avant t (bloqueur d'ordre zéro), NaN avant la première."""
    i = np.searchsorted(tA, t, side="right") - 1
    out = np.where(i >= 0, pA[np.clip(i, 0, None)], np.nan)
    return out


def servo(dossier):
    A, S, C, _ = lire_log(os.path.join(dossier, SERVO + ".log"))
    tA, pA = A[:, 0], phi_de_pas(A[:, 1])
    # consignes : seulement les changements (le firmware renvoie parfois la même valeur)
    k = np.r_[True, np.diff(A[:, 1]) != 0]
    ecrire(os.path.join(ICI, "servo", SERVO + "_consignes.csv"),
           ["essai servo ST3025 du 14/11/2026, consignes aléatoires (horloge ESP32, s ; angle de tête rad, φ = -(pas - 2112.65)*2*pi/4096)"],
           ["t_s", "phi_cmd_rad"], np.c_[tA[k], pA[k]], ["%.6f", "%.5f"])
    t = S[:, 0]
    gaz = np.interp(t, C[:, 0], C[:, 2]) / 1000.0
    M = np.c_[t, phi_de_pas(S[:, 1]), consigne_tenue(tA, pA, t), np.round(gaz, 3)]
    ecrire(os.path.join(ICI, "servo", SERVO + "_servo.csv.gz"),
           ["essai servo ST3025 du 14/11/2026 (100 Hz, horloge ESP32) ; phi = position lue du servo, phi_cmd = derniere consigne envoyee",
            "angles de tete en rad : phi = -(pas - 2112.65)*2*pi/4096 (4096 pas/tour, 0 = tete alignee avec le bras) ; gaz = fraction (moteur tournant)"],
           ["t_s", "phi_mes_rad", "phi_cmd_rad", "gaz"], M, ["%.6f", "%.5f", "%.5f", "%.3f"])


def pendule(dossier, nom):
    A, S, C, L = lire_log(os.path.join(dossier, nom + ".log"))
    t = S[:, 0]
    # angle du bras : codeur (500 Hz) au dernier échantillon avant le #S ; origine = bras pendant au repos (0), haut = π
    i = np.clip(np.searchsorted(C[:, 0], t, side="right") - 1, 0, None)
    pas = C[i, 1]
    if L is not None and len(L) > 10:
        # même origine que le firmware : α(#L) = pas·QA − off, off = médiane sur toutes les décisions
        off = np.median(L[:, 0] * QA - L[:, 1])
    else:
        off = C[0, 1] * QA          # essai sans #L : bras pendant au repos au départ
    alpha = pas * QA - off
    tA, pA = A[:, 0], phi_de_pas(A[:, 1])
    M = np.c_[t, alpha, phi_de_pas(S[:, 1]), consigne_tenue(tA, pA, t), C[i, 2] / 1000.0, C[i, 3]]
    ecrire(os.path.join(ICI, "pendule", nom + ".csv.gz"),
           ["essai du pendule inverse a poussee vectorielle, %s (100 Hz, horloge ESP32)" % nom,
            "alpha = angle du bras (rad, 0 = pendant, pi = haut, codeur 2400 pas/tour) ; phi = angle de la tete / bras (rad, servo 4096 pas/tour)",
            "phi_cmd = derniere consigne servo (rad) ; gaz = commande ESC (fraction) ; bus_V = tension du bus (V)"],
           ["t_s", "alpha_rad", "phi_rad", "phi_cmd_rad", "gaz", "bus_V"], M,
           ["%.4f", "%.5f", "%.5f", "%.5f", "%.3f", "%.2f"])


def moteur(dossier):
    for b in MOTEUR:
        for suf in ("", "_rd", "_tlm"):
            src = os.path.join(dossier, b + suf + ".csv")
            with open(src, "rb") as fi, gzip.open(os.path.join(ICI, "moteur", b + suf + ".csv.gz"), "wb", compresslevel=9) as fo:
                shutil.copyfileobj(fi, fo)
    for a, b in MOTEUR_PETITS.items():
        shutil.copy(os.path.join(dossier, a), os.path.join(ICI, "moteur", b))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--moteur"); ap.add_argument("--pendule")
    a = ap.parse_args()
    if a.moteur:
        moteur(a.moteur)
    if a.pendule:
        servo(a.pendule)
        for n in PENDULE:
            pendule(a.pendule, n)
