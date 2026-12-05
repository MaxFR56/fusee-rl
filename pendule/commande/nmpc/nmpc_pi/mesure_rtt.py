#!/usr/bin/env python3
"""Latence PC de calcul → Pi (UDP 100 Hz, le PC de calcul initie) : RTT brut de chaque paquet → resultats/rtt_<nom>.npy
(colonnes : instant d'envoi relatif (s), RTT (s), NaN si perdu). Usage : python mesure_rtt.py durée_s nom [taille_octets]"""
import socket, time, struct, sys
import numpy as np
D = float(sys.argv[1]); nom = sys.argv[2]; taille = int(sys.argv[3]) if len(sys.argv) > 3 else 64
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.setblocking(False)
N = int(D * 100); t_env = np.zeros(N); rtt = np.full(N, np.nan)
t0 = time.time(); pad = b"x" * max(0, taille - 12)
for i in range(N):
    t_env[i] = time.time() - t0; s.sendto(struct.pack("!Id", i, t_env[i]) + pad, ("ADRESSE_PI", 47998))
    fin = t0 + (i + 1) * 0.01
    while time.time() < fin:
        try:
            d, _ = s.recvfrom(1024); j, _t = struct.unpack("!Id", d[:12]); rtt[j] = time.time() - t0 - t_env[j]
        except BlockingIOError: time.sleep(0.0003)
fin = time.time() + 2
while time.time() < fin:
    try:
        d, _ = s.recvfrom(1024); j, _t = struct.unpack("!Id", d[:12]); rtt[j] = time.time() - t0 - t_env[j]
    except BlockingIOError: time.sleep(0.001)
np.save(f"resultats/rtt_{nom}.npy", np.c_[t_env, rtt])
v = rtt[np.isfinite(rtt)] * 1e3
print(f"{nom}: {len(v)}/{N} reçus ; RTT méd {np.median(v):.1f} ms, 90 % {np.percentile(v,90):.1f}, 99 % {np.percentile(v,99):.1f}, max {v.max():.1f}, min {v.min():.1f}")
