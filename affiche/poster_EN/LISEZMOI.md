# Source de l'affiche imprimée (A0, anglais)

`poster_EN_A0.html` est la source de `../poster_EN_A0.pdf`, l'affiche imprimée pour la séance du 3 décembre 2026.
Fichiers utilisés par la page :

- `style_v2.css` : mise en page A0 portrait (unités physiques : 1 pt à l'écran = 1 pt imprimé) ;
- `polices/` : polices variables Archivo et Source Serif 4 (licence OFL, `polices/OFL-*.txt`), déclarées dans `polices/polices_v2.css` ;
- `fig/` : figures vectorielles (trajectoires de la figure 1, schéma du banc) ;
- `img/fusee_profil.png` : rendu de la CAO de la fusée.

Relire : ouvrir `poster_EN_A0.html` dans un navigateur. Imprimer : Chromium, « Imprimer en PDF », format A0 portrait,
marges nulles, graphiques d'arrière-plan activés. Les chiffres viennent des volets D (commande optimale), E (apprentissage)
et G (budget de calcul) ; ils sont recalculables avec `make figures` (voir `resultats/tableau_final.md`).
