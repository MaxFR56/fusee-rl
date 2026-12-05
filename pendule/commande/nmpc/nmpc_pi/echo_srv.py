#!/usr/bin/env python3
"""Écho UDP (Pi) : renvoie chaque paquet à l'adresse source ; s'arrête après 30 s sans paquet."""
import socket, sys
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(("0.0.0.0", int(sys.argv[1]) if len(sys.argv) > 1 else 47998)); s.settimeout(30)
try:
    while True:
        d, a = s.recvfrom(512); s.sendto(d, a)
except socket.timeout:
    pass
