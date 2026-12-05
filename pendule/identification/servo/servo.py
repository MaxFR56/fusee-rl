#!/usr/bin/env python3
"""Envoie une commande à l'outil_servo et affiche la réponse : servo.py R 56 2 | servo.py POS ..."""
import os, sys, time, subprocess
P = '/dev/ttyACM0'
def cmd(ligne, attente=1.0):
    subprocess.run(['stty', '-F', P, '115200', 'raw', '-echo'], check=True)
    fd = os.open(P, os.O_RDWR | os.O_NOCTTY); os.write(fd, (ligne + '\n').encode())
    buf = b''; t = time.time()
    while time.time() - t < attente and b'\n' not in buf:
        try: buf += os.read(fd, 1024)
        except BlockingIOError: pass
    os.close(fd); return buf.decode(errors='replace').strip()
if __name__ == '__main__':
    print(cmd(' '.join(sys.argv[1:])))
