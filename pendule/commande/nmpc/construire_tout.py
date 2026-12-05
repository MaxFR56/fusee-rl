#!/usr/bin/env python3
"""Génère et compile les solveurs acados de tous les réglages utilisés par evaluation.py."""
import evaluation as E, nmpc as N
for nom, r in E.reglages().items():
    N.construire(r, generer=True); print("compilé :", nom, f"horizon {r.horizon:.2f} s")
