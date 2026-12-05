"""Simulateur et environnement de la fusée TVC (projet IFT6162)."""
import jax

# Les GPU récents font les produits matriciels float32 en TF32 (~1e-3 relatif) par défaut : la pénétration au sol
# (~0,4 mm) et les rotations en seraient faussées. Précision complète partout.
jax.config.update('jax_default_matmul_precision', 'highest')
