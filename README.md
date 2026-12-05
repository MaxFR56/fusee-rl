# fusee-rl — Landing a thrust-vectored rocket with slow actuators: MPC vs. amortized policies

Course project for **IFT6162 (Reinforcement learning and optimal control, Mila / Université de Montréal, fall 2026)**.
Poster session: 3 December 2026. Résumé en français plus bas ([↓ Résumé](#résumé-en-français)).

**Project website**: https://maxfr56.github.io/fusee-rl/ (French) · https://maxfr56.github.io/fusee-rl/index.en.html (English) — one page: 3D replays of real simulator traces, navigable
3D CAD of the rocket and of the physical thrust-vectored pendulum bench, interactive figures driven by the recorded
results. Source in `site/`, deployed by GitHub Pages from this repository (`.github/workflows/pages.yml`); it also
works locally from `site/index.html` (`file://`).  CAD export: `cao/`; replayed
traces: `make traces-site`. The poster QR code points to the same address (`publication.json`).
**Printed poster** (A0, English): `affiche/poster_EN_A0.pdf`.

## The problem

A vehicle descending on a vectored thrust must reach a target point and touch down **upright, slowly and at the right
place**, starting from an arbitrary position and velocity. What makes it hard:

- **bounded thrust** (and, for a real reusable stage, a thrust floor above the weight: no hovering possible);
- **slow, delayed actuators**: the gimbal is driven by servos (rate limit, 15-25 ms delay), the motors have a 30 ms
  time constant; the gimbal saturates during the manoeuvre;
- **hard constraints**: ground, glide-slope cone, tilt at touchdown;
- **the horizon matters**: braking, translating then straightening up must be planned seconds ahead — a greedy,
  step-by-step controller fails (`docs/formulation.md` §6; horizon ablation in `docs/controle_optimal.md` §6).

## The system

| | Demonstrator (main results) | Reusable stage (generality) |
|---|---|---|
| What | the author's electric TVC rocket, real parameters from CAD and bench data | a CALLISTO-class stage (Lee & Lee 2023 benchmark; class as judged by Carradori 2024) |
| Mass, thrust | 1.293 kg (CAD), 0-25.1 N at half charge (T/W 1.98; 2.31 full battery, 1.87 low battery) | 4 000 → 3 753 kg, 40-100 kN (T_min > weight) |
| Actuator | 2-axis gimbal ±15°, 2 coaxial counter-rotating propellers (roll by differential speed) | gimbal ±10° at 15 °/s |
| Model | **6-DoF JAX simulator** (`fusee_rl/dynamique.py`, `env.py`): rigid body, gimbal servo cascade with rate limit and delay, motor dynamics, battery sag, aerodynamics, vortex ring state, ground contact, Dryden wind, noisy delayed sensors, Kalman estimator | planar model with variable mass (`fusee_rl/etage/`) |
| Parameters | `params/fusee_params.json` (111 values, each with its unit and source category; a sampling range where one is defined); actuator constants re-derived from the published bench data in `donnees/` | `params/etage_callisto.json` |

Controllers compared on **the same 1 000 paired episodes per test battery** (same initial states, disturbances and
sensor noise; same estimator, constraints and touchdown logic): cascade PID, LQR, ZEM/ZEV guidance (D'Souza 1997),
**nonlinear MPC** (iLQR, 25 Hz, 0.8 s horizon, disturbance estimation), **amortized policy** (MLP 48×48 trained by
DAgger to imitate the MPC), PPO (fine-tuned from the amortized policy, and from scratch).
Test batteries: N (nominal), V (seen distribution), and unseen U-states, U-wind, U-model (model mismatch),
U-sensors, U-all.

## Main results

Success rate in %, N = 1 000 paired episodes per cell, [Wilson 95 % CI]. Full table: `resultats/tableau_final.md`.

| battery | cascade PID | LQR | ZEM/ZEV | **MPC** (ideal: ≈ 320 ms per decision on the ESP32-S3, estimated) | MPC delayed 320 ms (full MPC, embedded) | MPC N = 14, 1 iteration (fits in 40 ms, estimated) | **amortized policy 48×48** (0.17 ms, estimated), 3 seeds, mean ± sd | PPO from scratch |
|---|---|---|---|---|---|---|---|---|
| V (seen) | 69.2 | 74.3 | 49.7 | 92.9 [91.1-94.3] | 81.9 | 91.2 | **92.1 ± 0.1** | 66.3 |
| U-states | 44.6 | 37.9 | 11.2 | 73.0 | 52.6 | 72.0 | **72.4 ± 0.7** | 34.4 |
| U-wind (5-8 m/s) | 5.9 | 4.9 | 2.2 | 13.1 | 8.5 | 12.4 | 11.4 ± 0.4 | 1.8 |
| U-model | 32.9 | 15.0 | 18.1 | 64.2 | 52.4 | 68.2 | **66.7 ± 1.0** | 28.3 |
| U-sensors | 4.9 | 7.5 | 3.8 | 9.0 | 6.9 | 7.4 | 8.0 ± 0.5 | 7.3 |

1. **The horizon matters.** The MPC beats every baseline on N, V, U-states, U-wind and U-model (McNemar
   p ≤ 0.002). Horizon ablation on V: 0.4 / 0.8 / 1.2 / 1.6 / 2.4 s → 82 / 93 / 92 / 90 / 36 % (`d_ablations_mpc.png`).
2. **Learning does real work: amortizing the MPC.** A 3 900-parameter MLP trained by DAgger lands as often as the MPC, within the resolution of the test,
   on seen and unseen conditions (V: 92.1 ± 0.1 % over 3 seeds vs 92.9 %, p ≥ 0.15 for each seed; one seed is 1-2 points
   lower on U-sensors, p = 0.008, another on U-wind, p = 0.02), and better under
   model mismatch for 2 seeds out of 3 (U-model, p < 0.05). Cost: 0.17 ms instead of ≈ 320 ms on the ESP32-S3
   (both estimated at 50 MFLOP/s, not measured). Behaviour cloning alone is not enough on the stage (56 % → 97 % with DAgger). PPO from scratch
   plateaus at 66 % after 3·10⁹ steps; PPO fine-tuning brings nothing measurable.
3. **At equal embedded compute** (`docs/figures/g_budget_calcul.png`): the full MPC, run with the latency of one solve
   on the ESP32-S3 (320 ms estimated, latency-compensated), drops to 81.9 % on V (p = 2·10⁻²² against the policy) and 52.4 %
   on U-model. A 2-iteration MPC (120 ms) reaches 88.4 %. The best MPC that fits in one 40 ms period (horizon cut to
   0.56 s, 1 iLQR iteration) shows no detectable difference from the policy (91.2 %, p = 0.13), but with no margin: if the real
   throughput is half the assumed 50 MFLOP/s, only N = 7 fits and success falls to 30 %. Per decision, the policy needs
   ≈ 220 times less computation than this reduced MPC (37.8 ms vs 0.17 ms, estimated; ≈ 55 times less per second of
   flight, since the policy decides at 100 Hz and the MPC solves at 25 Hz) and ≈ 1 840 times less than the full MPC. Latency compensation matters: without it, the 320 ms MPC lands 11 %.
4. **Reusable stage (planar model, part H, `docs/etage.md`):** protocol and seven test batteries frozen before
   evaluation. Published-architecture baseline (convex guidance re-solved at 2 Hz + PD attitude): 97.5 % seen, but
   0 % under a 5 % thrust deficit, the single factor behind the former "0 % unseen". An oracle proves 94-100 % of
   unseen episodes feasible (none proven impossible). The broadened amortized policy (DAgger, privileged teacher)
   goes from 6.6 % to 78.5 % on the combined unseen set (McNemar p < 10⁻²⁰⁰) and from 30.9 % to 100 % under the
   thrust deficit; its tuned teacher (expert v3) still does better on most batteries (82.4 % combined).
5. **Checks:** published reproductions R1 (Açıkmeşe & Ploen 2007: 398.9 vs 399.5 kg) and R2 (Lee & Lee, 3-DoF:
   247.0 vs 247.4 kg) in `pytest` (they test the guidance solver, not the closed loop); actuator constants re-derived
   from the raw bench data within 1-14 % (`donnees/README.md`); simulator unit and limit-case tests
   (`docs/modele.md` §7).

6. **Why not 100 %? An a-posteriori bound** (part F, `docs/controle_optimal_v2.md`). For each of the 7 000 test
   episodes we searched for a successful landing with perfect knowledge of the model, the state and the future
   disturbances (privileged closed loop, exact-model MPPI), and certified physical impossibility where we could
   (maximal vertical braking). On V a successful landing **exists in 100 %** of episodes; the best real controller
   reaches 96.5 %, the amortized policy 92 %. On U-sensors a landing exists in 99 % but the MPC lands 9 %: with the
   true state (no estimator) it lands 95 %. **What is missing is mostly information (state, future wind), not horizon** (controller structure still costs
   ≈ 2.6 points on V).

   | battery | feasible | proven impossible | undetermined | best real controller (parts D-F) | success / feasible |
   |---|---|---|---|---|---|
   | V | 100 % | 0 | 0 | 96.5 (MPC + tuned references) | 96.5 |
   | U-states | 82 % | 4.3 % | 13.7 % | 73.9 (MPC + LQR terminal cost) | 90 |
   | U-wind | 75 % | 0 | 25 % | 13.9 (CMA-ES PID + references) | 19 |
   | U-model | 97 % | 0 | 3 % | 67.9 (amortized policy) | 70 |
   | U-sensors | 99 % | 0 | 1 % | 10.1 (LQR + integral) | 10 |

7. **More optimal control, tuned fairly** (CMA-ES / validation seeds only, never the test seeds; success on V /
   U-states / U-model): CMA-ES-tuned cascade PID 86.5 / 56.0 / 31.3; CMA-ES PID with tuned references **95.9** /
   47.8 / 56.2 (beats the MPC on the tuning distribution, p = 0.0009, generalizes worse, p = 3·10⁻⁴⁹ on U-states);
   LQR + integral action 80.2 / 34.7 / 37.2; MPC + infinite-horizon LQR terminal cost 93.3 / 73.9 / 63.2 (same as
   the MPC: the horizon is not the bottleneck); MPC + tuned references 96.5 / 56.4 / 64.7; MPPI 82.2 / 68.2 / 48.1.
8. **Published references reproduced**: Açıkmeşe & Ploen 2007 (398.9 vs 399.5 kg), Lee & Lee benchmark (3-DoF,
   247.0 vs 247.4 kg), **Gaudet et al. 2020 DR/DV guidance on its own 10 000-episode Monte-Carlo** (241 ± 15 vs
   279 ± 14 kg, same σ; the gap comes from an unpublished gravity parameter in t_go: 0.5-0.7 g gives 261-284 kg).
   Full table: `resultats/tableau_final.md` (section "Volet F"), `experiences/resultats_f/tableau.md`.
9. **Information and robustness** (part I, `docs/apprentissage_v2.md`): with the MTF-01 rangefinder actually bought
   (8 m range, realistic noise), U-sensors success rises from 9.0 to 56.7 % for the MPC and from 8.0 to 57.5 % for
   the policy (3 seeds; p < 10⁻¹²³ for each); feeding the raw measurement to the policy adds nothing and makes it
   fragile when the sensor is absent. Domain randomization calibrated on the bench data: 67.8 ± 0.8 % on U-model vs
   64.2 % for the MPC (p < 0.01 for each seed), +1.1 points over the policy without it (not significant).

Figures (all in `docs/figures/`): `f_borne_a_posteriori.png` + `f_succes_faisables.png` (feasible vs achieved),
`f_decomposition_echecs.png` (why episodes fail), `f_gaudet_drdv.png`, `e_succes_batteries.png` (all methods, all batteries), `g_budget_calcul.png` (equal compute),
`d_ablations_mpc.png` (horizon), `h_succes_batteries.png` + `h_faisabilite.png` (stage), `i_information.png` +
`i_robuste.png` (information), `e_calcul.png` (embedded cost). Every figure title states its conclusion.

## Parts of the project

The work is split into parts identified by a letter, used in folder and script names (`experiences/<letter>_*.py`,
`experiences/resultats_<letter>/`) and in table headings ("Volet F" = part F):

| letter | part | document |
|---|---|---|
| A | parameters (CAD, bench, datasheets) | `params/fusee_params.md` |
| B | 6-DoF simulator | `docs/modele.md` |
| C | literature and problem formulation (C2: convex reproductions R1/R2) | `docs/litterature.md`, `docs/formulation.md` |
| D | optimal control: baselines and MPC | `docs/controle_optimal.md` |
| E | learning: amortized policy, PPO | `docs/apprentissage.md` |
| F | a-posteriori bound, fairly tuned optimal control | `docs/controle_optimal_v2.md` |
| G | equal embedded compute budget, training seeds | `resultats/tableau_final.md` |
| H | reusable stage | `docs/etage.md` |
| I | information (rangefinder) and model-mismatch robustness | `docs/apprentissage_v2.md` |
| M | validation, measured vs simulated (bench pendulum) | `experiences/resultats_m/resume.md` |
| S | website traces | `experiences/s_grille_traces.py`, `experiences/site_traces.py` |

## Install

Tested with Python 3.12 and JAX 0.12.0.1 on Linux (GPU: CUDA 12 wheels, `jax[cuda12]`; CPU is enough for the tests and `make figures`).

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt            # GPU (CUDA 12)
# CPU only (enough for the tests and `make figures`):
.venv/bin/pip install "jax==0.12.0.1" numpy==2.5.4 scipy==1.18.1 matplotlib==3.11.2 optax==0.2.9 pytest==9.2.0 cvxpy==1.9.3 clarabel==0.11.1 qrcode==8.2 pypng==0.20220715.0
```

## Reproduce

| command | what | time |
|---|---|---|
| `make tests` | full test suite, 75 tests (simulator units and limit cases, estimator, MPC, RL, published reproductions R1/R2, bench data, latency, a-posteriori bound, reusable stage) | ≈ 8 min on a free GPU (runs on CPU too, much slower); `test_debit_gpu` fails on a busy GPU (throughput threshold) |
| `.venv/bin/python -m pytest -m "not lent" tests` | fast subset, 45 tests: every test not marked `lent` (closed-loop campaigns and training are marked, see `tests/conftest.py`) | ≈ 3 min on CPU |
| `make tests-rapides` | parameters, bench data, published reproductions | ≈ 1-2 min CPU |
| `make figures` | regenerates the figures and tables (`docs/figures/{d,e,f,g,h,i}_*.png`, `resultats/tableau_final.md` with sections F, H, I, `experiences/resultats_*/tableau.md`) **and the website data** (`site/donnees/`, QR) from the recorded raw results (`experiences/resultats_*/brut/*.npz`, JSON), **no GPU**; figures and tables are identical run to run (`docs/figures/d_traces.png`, which replays four episodes, and the floating-point site data may differ at the 1e-5 level); the printed poster and its source are in `affiche/` | ≈ 2 min CPU |
| `make site` / `make tester-site` | website data only / end-to-end test of the website in a headless Chromium (http and `file://`, every control, no console error, no external request; needs `pip install --target "$PWTEST" playwright`, `PWTEST` defaulting to `$HOME/.pwtest`) | < 1 min / ≈ 1 min |
| `make tout` | recomputes the main pipeline from scratch: simulator validation (B), control campaigns (D), learning (E), compute budget (G) and the site traces, then the figures (`experiences/tout.sh`); parts F, H and I are re-read from their recorded results (their own commands are in `docs/controle_optimal_v2.md` §8, `docs/etage.md` §9, `docs/apprentissage_v2.md` §7) | ≈ 6-8 h on an RTX 5090 |
| `make donnees` | prints the actuator constants re-derived from the bench data | seconds |

Raw results are committed (per-episode success and metrics for every method and battery), so every number of the
poster can be checked without recomputation. DAgger datasets (≈ 0.7 GB each) are not committed; they are regenerated
by `make tout`.

## Repository layout

```
fusee_rl/            simulator and controllers (Python/JAX)
  dynamique.py env.py      6-DoF dynamics, environment, sensors, wind, domain randomization
  controle/                estimator, baselines (PID, LQR, ZEM/ZEV), MPC (iLQR), evaluation (batteries, Wilson, McNemar);
                           part F: oracle.py (privileged closed loop, exact-model MPPI), relaxation.py (impossibility
                           certificates), reglage.py (CMA-ES), lqr_integral.py, mpc_plus.py (terminal cost, MPPI)
  latence.py               MPC run with the latency of an embedded computer (equal-compute comparison)
  rl/                      amortized policy (DAgger), PPO, RL environment
  etage/                   reusable stage (planar model, expert, policy)
params/              physical parameters with sources (CAD masses/inertias, propulsion, aero, stage)
donnees/             bench data (motor/propeller, servo, pendulum test logs) + provenance + identification
pendule/             the physical test bench itself: firmware, identification scripts, pendulum model, NMPC and learned
                     policy that ran on it (French)
experiences/         one script per experiment, prefixed by its part letter (b_, c2_, d_, e_, f_, g_, h_, i_, m_, s_,
                     site_), results in resultats_<letter>/ (JSON, raw npz, logs); tout.sh = make tout
resultats/           final table, C export of the policies for the ESP32-S3, traces for the interactive figure
tests/               pytest suite (long tests marked `lent`, see pytest.ini)
outils/              maintenance scripts (end-to-end website test in headless Chromium)
docs/                model, formulation, optimal control, learning, reusable stage, literature, figures
affiche/             the printed poster (poster_EN_A0.pdf) with its HTML/CSS/SVG source (poster_EN/)
cao/                 3D models of the rocket and of the bench for the website (glb/) and their FreeCAD export scripts (outils/)
esp32_bench/         PlatformIO benchmark to time the policy and the MPC kernels on an ESP32-S3
site/                the one-page website (generated data in site/donnees/, tests in outils/tester_site.py)
LICENSE, LICENSE-DATA, CITATION.cff  MIT (code), CC BY 4.0 (data, results, figures, documents, poster, 3D models;
                     exact split at the end of LICENSE), citation metadata
```

## Limitations

- **Simulation results.** The MPC and the simulator share the same family of equations (nominal parameters in the
  MPC); U-model is the only model-mismatch test. No real flight yet.
- **Embedded cost is estimated, not measured**: FLOP counted by XLA, converted at 50 MFLOP/s for the ESP32-S3 (the
  same hypothesis for the MPC and the policy). The latency sweep in `g_budget_calcul.png` shows how the conclusion
  depends on it.
- **Seen/unseen hygiene**: three documented deviations (MPC horizon changed after a look at U-*, touchdown shock
  detection added after a preview, stage expert v2 designed after seeing the unseen set); both versions are reported. Part F adds a presentation choice made after seeing a test ("MPC + references" reported as an ablation), and the stage has ordering caveats (`docs/etage.md` §8).
- U-wind and U-all are partly outside the physical envelope. The a-posteriori bound of part F quantifies it, but
  "feasible" means feasible **in our simulator** with perfect knowledge; undetermined episodes (U-states 14 %,
  U-wind 25 %, U-all 70 %) are neither proven feasible nor proven impossible, so success / feasible is an upper bound.
- The **reusable stage** is a separate **planar** model (x, z, pitch; variable mass), **not** the 6-DoF simulator,
  with assumed time constant and drag. The broadened training distribution E was defined knowing the ranges (not
  the results) of the unseen batteries, so part of the stage "unseen" test is interpolation (`docs/etage.md` §8);
  one training seed per stage method. The R2 benchmark (247.4 kg) is reproduced by the guidance solver; in closed loop
  with a slow gimbal the stage uses 309-335 kg. T_min equals the weight at 4 077 kg: draws above that (up to 4 100 kg in V, 4 200 kg in half of the
  unseen set) start with T_min slightly below the weight.
- GPU reductions are not deterministic: ±1-2 points between reruns (inside the CIs).
- Bench data: isolated propeller (not coaxial), 12 V (not 6S), ST3025 servo (same firmware family as the STS3032).

## References (main)

- B. Açıkmeşe, S. R. Ploen, *Convex programming approach to powered descent guidance for Mars landing*, JGCD 30(5):1353-1366, 2007, doi:10.2514/1.27553 (reproduced by `tests/test_reproduction.py`).
- K. Lee, D. Lee, Proc. IMechE Part G 237(8):1816-1834, 2023, doi:10.1177/09544100221138350 (CALLISTO-class benchmark: 12.12 s, 247.4 kg; figures as reported by Carradori).
- J. Carradori, *6-DOF atmospheric rocket landing guidance using meta-RL*, MSc thesis, TU Delft, 2024 (stage parameters, LQR 39 % baseline).
- C. D'Souza, *An optimal guidance law for planetary landing*, AIAA GNC Conference, 1997, AIAA-97-3709 (ZEM/ZEV guidance).
- S. Ross, G. Gordon, J. A. Bagnell, *A reduction of imitation learning and structured prediction to no-regret online learning* (DAgger), AISTATS 2011, arXiv:1011.0686.
- J. Schulman et al., *Proximal policy optimization algorithms*, arXiv:1707.06347, 2017.
- B. Gaudet, R. Linares, R. Furfaro, *Deep reinforcement learning for six degree-of-freedom planetary landing*, Adv. Space Res. 65(7):1723-1741, 2020, arXiv:1810.08719.
- Full annotated list (30 references, all checked): `docs/litterature.md`.

---

## Résumé en français

**Problème.** Faire atterrir debout, à un point visé, une fusée à poussée vectorielle qui part de n'importe quelle
position et vitesse, avec une poussée bornée, des actionneurs lents et retardés (servos du cardan, moteurs) et des
contraintes dures (sol, cône, inclinaison). L'horizon compte : freiner, se rapprocher puis se redresser se décide des
secondes à l'avance.

**Système.** Démonstrateur : la fusée électrique TVC de l'auteur (1,293 kg d'après la CAO, 2 hélices coaxiales sur cardan 2 axes),
simulée en 6 DDL dans JAX avec ses paramètres réels (CAO, données du banc publiées dans `donnees/`). Généralité :
un étage réutilisable de classe CALLISTO (modèle plan distinct, masse variable, poussée minimale supérieure au poids à la masse nominale).

**Méthode.** Baselines (cascade PID, LQR, guidage ZEM/ZEV), MPC non linéaire iLQR, politique amortie du MPC par
DAgger (réseau 48×48), PPO ; 1 000 épisodes appariés par batterie (vu, non vu), IC de Wilson, test de McNemar.

**Résultats** (N = 1 000 épisodes appariés par case ; tableau complet : `resultats/tableau_final.md`).
- Le MPC bat toutes les baselines (V : 92,9 % contre 74,3 % au mieux) ; l'horizon compte (0,4 s : 82 % ; 2,4 s : 36 %).
- La politique amortie (3 900 paramètres) ne diffère pas du MPC de façon détectable sur le vu et le non vu (V : 92,1 ± 0,1 % sur 3 graines ; une graine moins bonne sur U-capteurs, une sur U-vent). Elle
  fait mieux sur le modèle faux pour 2 graines sur 3 (U-modele : 66,7 ± 1,0 % contre 64,2 %), en 0,17 ms au lieu
  d'environ 320 ms sur l'ESP32-S3 (temps estimés tous deux à 50 MFLOP/s, non mesurés).
- À budget de calcul embarqué égal :
  - le MPC complet, retardé de 320 ms (estimées), tombe à 81,9 % ;
  - le meilleur MPC qui tient en 40 ms (horizon 0,56 s, 1 itération) ne diffère pas de la politique de façon détectable (91,2 %, p = 0,13), mais
    sans marge : à débit deux fois plus faible, il tombe à 30 % ;
  - par décision, la politique demande environ 220 fois moins de calcul que ce MPC réduit (37,8 ms contre 0,17 ms,
    estimées ; environ 55 fois moins par seconde de vol, la politique décidant à 100 Hz et le MPC résolvant à 25 Hz),
    et environ 1 840 fois moins que le MPC complet.
- Étage (modèle plan séparé, pas le simulateur 6 DDL ; volet H) : baseline publiée (guidage convexe 2 Hz + PD)
  97,5 % sur le vu mais 0 % avec 5 % de poussée en moins ; 94-100 % des non vus prouvés faisables ; politique élargie
  (DAgger, enseignant privilégié) 6,6 → 78,5 % sur le non vu combiné.
- Information (volet I) : avec le télémètre MTF-01, U-capteurs passe de 9 à 57 % (MPC) et de 8 à 57 % (politique).
- **Pourquoi pas 100 %** (volet F) : sur V, un atterrissage réussi existe dans 100 % des épisodes (connaissance
  parfaite) ; le meilleur contrôleur réel en réussit 96,5 % (MPC + références réglées), la politique amortie 92 %.
  Ce qui manque est l'information (état exact, vent futur), pas l'horizon : avec l'état vrai (sans estimateur), le MPC passe de
  9 à 95 % sur U-capteurs.
- Contrôle optimal réglé équitablement (CMA-ES, graines de validation) : PID réglé 86,5 % sur V, PID + références
  95,9 % (meilleur que le MPC sur V, moins bon hors distribution), LQR + intégrale 80,2 %, MPC + coût terminal 93,3 %,
  MPPI 82,2 %. Gaudet 2020 reproduit sur son propre banc (241 ± 15 kg contre 279 ± 14 kg ; écart expliqué).

**Volets.** Les lettres des noms de dossiers et de scripts désignent les volets du projet : A paramètres, B simulateur,
C littérature (C2 : reproductions convexes), D commande optimale, E apprentissage, F borne a posteriori, G budget de calcul,
H étage, I information, M validation (mesuré contre simulé), S site (tableau ci-dessus).

**Refaire.** `make tests` (ou `pytest -m "not lent"` pour le sous-ensemble rapide) ; `make figures` (toutes les figures et tous les tableaux de l'affiche, sans GPU, ≈ 2 min ; figures et tableaux identiques d'une exécution à l'autre, sauf quatre épisodes rejoués et des flottants au niveau 10⁻⁵) ; `make tout` (tout recalculer, GPU, ≈ 6-8 h).

**Limites.** Résultats de simulation (le MPC et le simulateur partagent la même famille d'équations) ; coût ESP32
estimé et non mesuré ; trois entorses documentées à la règle du non vu ; étage en modèle plan ; non-déterminisme GPU
de ±1-2 points.
