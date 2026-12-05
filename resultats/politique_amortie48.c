#include <math.h>
#include "politique_amortie48.h"
static void couche(const float *w, const float *b, const float *x, float *y, int n_in, int n_out, int act) {
  for (int j = 0; j < n_out; j++) { float s = b[j]; const float *wj = w + j * n_in;
    for (int i = 0; i < n_in; i++) s += wj[i] * x[i]; y[j] = act ? tanhf(s) : s; } }
void politique_amortie48(const float *f, float *sortie) {
  float a[48], b[48];
  for (int i = 0; i < 28; i++) a[i] = (f[i] - pol_amortie48_mu[i]) / pol_amortie48_sig[i];
  couche(pol_amortie48_w0, pol_amortie48_b0, a, b, 28, 48, 1);
  couche(pol_amortie48_w1, pol_amortie48_b1, b, a, 48, 48, 1);
  couche(pol_amortie48_w2, pol_amortie48_b2, a, sortie, 48, 3, 0);
}
