#include <math.h>
#include "politique_amortie.h"
static void couche(const float *w, const float *b, const float *x, float *y, int n_in, int n_out, int act) {
  for (int j = 0; j < n_out; j++) { float s = b[j]; const float *wj = w + j * n_in;
    for (int i = 0; i < n_in; i++) s += wj[i] * x[i]; y[j] = act ? tanhf(s) : s; } }
void politique_amortie(const float *f, float *sortie) {
  float a[64], b[64];
  for (int i = 0; i < 28; i++) a[i] = (f[i] - pol_amortie_mu[i]) / pol_amortie_sig[i];
  couche(pol_amortie_w0, pol_amortie_b0, a, b, 28, 64, 1);
  couche(pol_amortie_w1, pol_amortie_b1, b, a, 64, 64, 1);
  couche(pol_amortie_w2, pol_amortie_b2, a, sortie, 64, 3, 0);
}
