# fusee-rl — commandes de reproduction (voir README.md)
PY ?= .venv/bin/python
CPU = JAX_PLATFORMS=cpu
.PHONY: aide tests tests-rapides figures site tester-site traces-site donnees tout

aide:
	@echo "make tests          suite de tests complète (75 tests, ≈ 8 min GPU ; sous-ensemble rapide : pytest -m 'not lent', 45 tests)"
	@echo "make tests-rapides  paramètres, données du banc, reproductions publiées (< 1 min, CPU)"
	@echo "make figures        figures docs/figures/, tableaux (dont resultats/tableau_final.md, sections F, H, I) et données du site depuis les résultats bruts (CPU, ≈ 2 min) ; affiche : affiche/poster_EN/ (source du PDF imprimé)"
	@echo "make site           données du site d'une page seules (site/donnees, QR ; CPU, ≈ 2 min)"
	@echo "make tester-site    site testé de bout en bout dans un Chromium headless (http et file://, bureau et téléphone, toutes les interactions)"
	@echo "make traces-site    traces 3D rejouées pour le site (experiences/site_traces.py -> experiences/resultats_site/, GPU, ≈ 50 min)"
	@echo "make donnees        constantes des actionneurs recalculées depuis les données du banc"
	@echo "make tout           tout recalculer depuis zéro (GPU, ≈ 6-8 h), puis make figures"

tests:
	$(PY) -m pytest -q tests

tests-rapides:
	$(CPU) $(PY) -m pytest -q tests/test_params.py tests/test_donnees.py tests/test_reproduction.py

# Figures et tableaux, sans GPU, à partir des npz bruts enregistrés (aucune simulation longue :
# d_figures.py rejoue 4 épisodes pour d_traces.png). g_figures.py en dernier : il écrit resultats/tableau_final.md
# à partir des tableaux de D-G et des JSON de F, H et I.
figures:
	$(CPU) $(PY) experiences/d_figures.py
	$(CPU) $(PY) experiences/e_figures.py
	$(CPU) $(PY) experiences/f_analyse.py
	$(CPU) $(PY) experiences/h_analyse.py
	$(CPU) $(PY) experiences/i_figures.py
	$(CPU) $(PY) experiences/g_figures.py
	$(CPU) $(PY) site/construire.py

# Site d'une page (site/, publié tel quel par .github/workflows/pages.yml) : données depuis les résultats, puis test.
site:
	$(CPU) $(PY) site/construire.py

# playwright hors du dépôt (pip install --target "$PWTEST" playwright, PWTEST par défaut $HOME/.pwtest) ; Chromium de playwright
traces-site:
	XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.6 $(PY) experiences/site_traces.py

tester-site:
	PYTHONPATH=$${PWTEST:-$$HOME/.pwtest} $(PY) outils/tester_site.py

donnees:
	$(CPU) $(PY) donnees/identification.py

tout:
	PY=$(PY) experiences/tout.sh

