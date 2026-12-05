#!/usr/bin/env python3
"""Angle du grand bras, en degrés depuis le lancement, sans commande au banc.

Depuis le PC : python3 $PENDULE_RL/banc/codeur/angle_pendule.py
Avec l’ESP32 en USB sur la machine courante : python3 angle_pendule.py /dev/ttyACM0
Utiliser hors pilotage, manette éteinte et alimentation moteur débranchée.
"""
import fcntl

HOTE_RELAIS = "<hôte relais SSH (facultatif)>"   # machine par laquelle on rebondit
HOTE_PI = "<adresse du Raspberry Pi>"           # Pi relié à l'ESP32 du pendule
import subprocess
import sys
import termios
import time


def afficher(port):
    import serial  # Installé sur le Pi ; inutile sur le PC pour la liaison SSH.

    if subprocess.run(["fuser", "-s", port]).returncode == 0:
        sys.exit(f"{port} est déjà utilisé. Le lecteur ne prend pas la main.")
    with serial.Serial(port, 115200, timeout=1, exclusive=True) as serie:
        fcntl.ioctl(serie.fileno(), termios.TIOCEXCL)
        print("Attente du codeur…  Ctrl+C pour arrêter.", flush=True)
        origine = None
        derniere = time.monotonic()
        while time.monotonic() - derniere < 5:
            champs = serie.read_until(size=256).rstrip().split(b",")
            # moteur_pendule v5 : #P,ms,gaz,sortie,bus,hacheur,codeur_pas,…
            if len(champs) != 16 or champs[0] != b"#P":
                continue
            try:
                pas = int(champs[6])
            except ValueError:
                continue
            if origine is None:
                origine = pas
            derniere = time.monotonic()
            angle = (pas - origine) * 360 / 2400
            print(f"\rAngle du bras : {angle:+9.2f}°", end="", flush=True)
        sys.exit("\nAucune trame de position #P depuis 5 s.")


if __name__ == "__main__":
    try:
        if len(sys.argv) == 1:
            # Exécuter le même fichier sur le Pi sans y installer une seconde copie.
            ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=6"]
            with open(__file__, "rb") as source:
                sys.exit(subprocess.run([*ssh, HOTE_RELAIS, *ssh, HOTE_PI, "python3", "-u", "-", "/dev/ttyACM0"], stdin=source).returncode)
        if len(sys.argv) != 2:
            sys.exit("Usage : python3 angle_pendule.py [port USB local]")
        afficher(sys.argv[1])
    except KeyboardInterrupt:
        print()
    except OSError as erreur:
        sys.exit(str(erreur))
