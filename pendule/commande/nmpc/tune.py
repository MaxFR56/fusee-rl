#!/usr/bin/env python3
"""Réglage : variantes du NMPC sur quelques tirages (NMPC seul). Usage : python tune.py N 'json1' 'json2' … -- scénarios"""
import os, sys, json, subprocess
args = sys.argv[1:]; n = args.pop(0)
i = args.index("--") if "--" in args else len(args)
variantes, scens = args[:i], args[i + 1:] or ["montee", "gaz35", "tete30", "retard80"]
for v in variantes:
    env = dict(os.environ, VARIANTE=v, QUI="nmpc", SUFFIXE="_tune")
    subprocess.run([sys.executable, "construire_tout.py"], env=env, capture_output=True)
    for sc in scens:
        if os.path.exists(f"resultats/{sc}_tune.json"): os.remove(f"resultats/{sc}_tune.json")
    out = subprocess.run([sys.executable, "evaluation.py", n] + scens, env=env, capture_output=True, text=True)
    lignes = [l for l in out.stdout.splitlines() if l.startswith("[")]
    print(f"=== {v}")
    if out.returncode: print(out.stderr[-1500:]); continue
    for sc in scens:
        R = json.load(open(f"resultats/{sc}_tune.json"))
        ok = [r for r in R if r["ok"]]
        tm = sorted(r["t_montee"] for r in ok if r["t_montee"] is not None)
        print(f"  {sc:9s} {len(ok)}/{len(R)}  montée méd {tm[len(tm)//2] if tm else None}  max {tm[-1] if tm else None}  "
              f"sans repomper {sum(1 for r in R for e in r.get('evenements', []) if e['recup'] is not None and e.get('dmax', 0) < 90)}/{sum(len(r.get('evenements', [])) for r in R)}  rms {sorted(r['rms_fin'] for r in R)[len(R)//2]:.2f}  échecs QP méd {sorted(r['echecs_qp'] for r in R)[len(R)//2]}", flush=True)
