// Banc de mesure du calcul embarqué sur ESP32-S3 (volet I, fusee-rl).
//
// Mesure, chacune sur des appels chronométrés UN PAR UN (esp_timer, µs ; et compteur de cycles CPU) :
//   1. politique : inférence de resultats/politique_amortie48.c (MLP 28-48-48-3 tanh, float32), 10 000 appels ;
//   2. gemv64 / gemv128 : produit matrice-vecteur dense y = A x (64×64, 128×128), pour le débit en FLOP/s ;
//   3. matmul16 : produit de matrices 16×16 (brique de la passe de Riccati, état réduit du MPC à 16 états) ;
//   4. riccati20 : passe arrière d'iLQR complète, n_x = 16, n_u = 4, horizon N = 20 (taille du MPC de D) ;
//   5. verif : sorties de la politique sur deux entrées fixes (contrôlées contre numpy par lire_mesure.py).
// Sortie : une ligne JSON sur le port série (115200 bauds), répétée toutes les 15 s.
#include <Arduino.h>
#include <esp_timer.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

extern "C" {
#include "politique_amortie48.h"
void politique_amortie48(const float *f, float *sortie);
}

#ifndef BANC_CARTE
#define BANC_CARTE "inconnue"
#endif
#ifndef BANC_DRAPEAUX
#define BANC_DRAPEAUX "?"
#endif

static const int N_APPELS = 10000;
static uint32_t lcg = 12345u;
static inline float alea() {  // uniforme [-1, 1], déterministe
  lcg = lcg * 1664525u + 1013904223u;
  return ((lcg >> 8) * (1.0f / 8388608.0f)) * 2.0f - 1.0f;
}

static int cmp_u32(const void *a, const void *b) {
  uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
  return (x > y) - (x < y);
}

// statistiques d'une série de durées (µs entiers, cycles)
struct Stats { double med_us, p99_us, min_us, max_us, moy_us, med_cycles; };
static uint32_t *t_us = nullptr, *t_cyc = nullptr;

static Stats stats(int n) {
  Stats s;
  double somme = 0;
  for (int i = 0; i < n; i++) somme += t_us[i];
  qsort(t_us, n, sizeof(uint32_t), cmp_u32);
  qsort(t_cyc, n, sizeof(uint32_t), cmp_u32);
  s.med_us = t_us[n / 2];
  s.p99_us = t_us[(int)(0.99 * (n - 1))];
  s.min_us = t_us[0];
  s.max_us = t_us[n - 1];
  s.moy_us = somme / n;
  s.med_cycles = t_cyc[n / 2];
  return s;
}

#define CHRONO(n, CORPS)                                         \
  for (int _i = 0; _i < (n); _i++) {                             \
    uint32_t _c0 = ESP.getCycleCount();                    \
    int64_t _t0 = esp_timer_get_time();                          \
    CORPS;                                                       \
    int64_t _t1 = esp_timer_get_time();                          \
    uint32_t _c1 = ESP.getCycleCount();                    \
    t_us[_i] = (uint32_t)(_t1 - _t0);                            \
    t_cyc[_i] = _c1 - _c0;                                       \
  }

// ------------------------------------------------------------------ noyaux d'algèbre linéaire (float32)
static float A128[128 * 128], x128[128], y128[128];
static float A64[64 * 64], x64[64], y64[64];

static void gemv(const float *A, const float *x, float *y, int n) {
  for (int i = 0; i < n; i++) {
    const float *a = A + i * n;
    float s = 0.f;
    for (int j = 0; j < n; j++) s += a[j] * x[j];
    y[i] = s;
  }
}

// C (m×n) = A (m×k) B (k×n) ; trA : A stockée transposée (k×m)
static void matmul(const float *A, const float *B, float *C, int m, int k, int n, bool trA) {
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++) {
      float s = 0.f;
      for (int l = 0; l < k; l++) s += (trA ? A[l * m + i] : A[i * k + l]) * B[l * n + j];
      C[i * n + j] = s;
    }
}

static float M16a[256], M16b[256], M16c[256];

// passe arrière d'iLQR (forme de Riccati), N pas : P_N = Qf ; pour k = N-1..0 :
//   Qxx = Lxx + A' P A ; Quu = Luu + B' P B ; Qux = B' P A ; qx = lx + A' p ; qu = lu + B' p
//   K = -Quu^{-1} Qux ; k = -Quu^{-1} qu (Cholesky 4×4) ; P = Qxx + Qux' K ; p = qx + Qux' k
static const int NX = 16, NU = 4, NH = 20;
static float RA[NH][NX * NX], RB[NH][NX * NU], RP[NX * NX], Rp[NX];
static float tAtP[NX * NX], tQxx[NX * NX], tBtP[NU * NX], tQuu[NU * NU], tQux[NU * NX], tK[NU * NX];
static float tqx[NX], tqu[NU], tk[NU];

static void chol_resoudre(float *S, float *Bm, int ncol) {  // S (4×4) sym. déf. pos., résout S X = Bm en place
  float L[NU * NU] = {0};
  for (int i = 0; i < NU; i++)
    for (int j = 0; j <= i; j++) {
      float s = S[i * NU + j];
      for (int l = 0; l < j; l++) s -= L[i * NU + l] * L[j * NU + l];
      L[i * NU + j] = (i == j) ? sqrtf(fmaxf(s, 1e-9f)) : s / L[j * NU + j];
    }
  for (int c = 0; c < ncol; c++) {
    float z[NU];
    for (int i = 0; i < NU; i++) {
      float s = Bm[i * ncol + c];
      for (int l = 0; l < i; l++) s -= L[i * NU + l] * z[l];
      z[i] = s / L[i * NU + i];
    }
    for (int i = NU - 1; i >= 0; i--) {
      float s = z[i];
      for (int l = i + 1; l < NU; l++) s -= L[l * NU + i] * Bm[l * ncol + c];
      Bm[i * ncol + c] = s / L[i * NU + i];
    }
  }
}

static void riccati() {
  for (int i = 0; i < NX * NX; i++) RP[i] = (i % (NX + 1) == 0) ? 1.f : 0.f;
  for (int i = 0; i < NX; i++) Rp[i] = 0.01f;
  for (int k = NH - 1; k >= 0; k--) {
    const float *A = RA[k], *B = RB[k];
    matmul(A, RP, tAtP, NX, NX, NX, true);           // A' P
    matmul(tAtP, A, tQxx, NX, NX, NX, false);        // A' P A
    for (int i = 0; i < NX; i++) tQxx[i * (NX + 1)] += 1.f;  // + Lxx (diagonal)
    matmul(B, RP, tBtP, NU, NX, NX, true);           // B' P
    matmul(tBtP, B, tQuu, NU, NX, NU, false);        // B' P B
    for (int i = 0; i < NU; i++) tQuu[i * (NU + 1)] += 1.f;  // + Luu
    matmul(tBtP, A, tQux, NU, NX, NX, false);        // B' P A
    matmul(A, Rp, tqx, NX, NX, 1, true);             // A' p
    matmul(B, Rp, tqu, NU, NX, 1, true);             // B' p
    for (int i = 0; i < NU * NX; i++) tK[i] = -tQux[i];
    for (int i = 0; i < NU; i++) tk[i] = -tqu[i];
    float S[NU * NU];
    memcpy(S, tQuu, sizeof S);
    chol_resoudre(S, tK, NX);
    memcpy(S, tQuu, sizeof S);
    chol_resoudre(S, tk, 1);
    for (int i = 0; i < NX; i++)                       // P = Qxx + Qux' K ; p = qx + Qux' k
      for (int j = 0; j < NX; j++) {
        float s = tQxx[i * NX + j];
        for (int l = 0; l < NU; l++) s += tQux[l * NX + i] * tK[l * NX + j];
        RP[i * NX + j] = s;
      }
    for (int i = 0; i < NX; i++) {
      float s = tqx[i];
      for (int l = 0; l < NU; l++) s += tQux[l * NX + i] * tk[l];
      Rp[i] = s;
    }
  }
}

static long flop_riccati() {  // multiplications-additions comptées 2 FLOP
  long f = 0;
  f += 2L * NX * NX * NX * 2;      // A'P, A'PA
  f += 2L * NU * NX * NX;          // B'P
  f += 2L * NU * NX * NU;          // B'PB
  f += 2L * NU * NX * NX;          // B'PA
  f += 2L * NX * NX + 2L * NU * NX;  // A'p, B'p
  f += 2L * (NU * NU * NU) + 2L * 2 * NU * NU * (NX + 1);  // Cholesky + résolutions
  f += 2L * NX * NX * NU + 2L * NX * NU;  // P, p
  return f * NH;
}

// ------------------------------------------------------------------ JSON
static String jstats(const char *nom, const Stats &s, int n, double flop, bool virgule = true) {
  char b[400];
  snprintf(b, sizeof b,
           "\"%s\":{\"n\":%d,\"med_us\":%.1f,\"p99_us\":%.1f,\"min_us\":%.1f,\"max_us\":%.1f,\"moy_us\":%.2f,"
           "\"med_cycles\":%.0f,\"flop\":%.0f,\"mflops_med\":%.2f}%s",
           nom, n, s.med_us, s.p99_us, s.min_us, s.max_us, s.moy_us, s.med_cycles, flop,
           flop / (s.med_cycles / (double)getCpuFrequencyMhz()), virgule ? "," : "");
  return String(b);
}

static const int NV = 64;
static float entrees[NV][POL_AMORTIE48_N_IN];
volatile float puits = 0.f;

void setup() {
  Serial.begin(115200);
  delay(1500);
  t_us = (uint32_t *)malloc(N_APPELS * sizeof(uint32_t));
  t_cyc = (uint32_t *)malloc(N_APPELS * sizeof(uint32_t));
  for (int v = 0; v < NV; v++)
    for (int i = 0; i < POL_AMORTIE48_N_IN; i++)
      entrees[v][i] = pol_amortie48_mu[i] + 1.5f * pol_amortie48_sig[i] * alea();
  for (int i = 0; i < 128 * 128; i++) A128[i] = alea();
  for (int i = 0; i < 64 * 64; i++) A64[i] = alea();
  for (int i = 0; i < 128; i++) x128[i] = alea();
  for (int i = 0; i < 64; i++) x64[i] = alea();
  for (int i = 0; i < 256; i++) { M16a[i] = alea(); M16b[i] = alea(); }
  for (int k = 0; k < NH; k++) {
    for (int i = 0; i < NX * NX; i++) RA[k][i] = ((i % (NX + 1)) == 0 ? 1.f : 0.f) + 0.01f * alea();
    for (int i = 0; i < NX * NU; i++) RB[k][i] = 0.1f * alea();
  }
}

void loop() {
  static int tour = 0;
  float out[POL_AMORTIE48_N_OUT];
  // flop de la politique : même décompte que fusee_rl/rl/politique.py n_flop (tanh comptée 20 FLOP)
  const double flop_pol = 2.0 * 28 + (2.0 * 28 * 48 + 48) + (2.0 * 48 * 48 + 48) + (2.0 * 48 * 3 + 3) + 20.0 * 96;

  CHRONO(N_APPELS, { politique_amortie48(entrees[_i % NV], out); puits += out[0] + out[1] + out[2]; });
  Stats sp = stats(N_APPELS);
  delay(5);
  CHRONO(N_APPELS, { gemv(A64, x64, y64, 64); puits += y64[_i & 63]; x64[_i & 63] += 1e-6f; });
  Stats s64 = stats(N_APPELS);
  delay(5);
  CHRONO(2000, { gemv(A128, x128, y128, 128); puits += y128[_i & 127]; x128[_i & 127] += 1e-6f; });
  Stats s128 = stats(2000);
  delay(5);
  CHRONO(N_APPELS, { matmul(M16a, M16b, M16c, 16, 16, 16, false); puits += M16c[_i & 255]; M16a[_i & 255] += 1e-6f; });
  Stats sm = stats(N_APPELS);
  delay(5);
  CHRONO(1000, { riccati(); puits += RP[_i & 255]; });
  Stats sr = stats(1000);

  // vérification numérique : entrée = mu (entrée normalisée nulle) puis mu + 0,5 sigma (-1)^i
  float f0[POL_AMORTIE48_N_IN], f1[POL_AMORTIE48_N_IN], o0[3], o1[3];
  for (int i = 0; i < POL_AMORTIE48_N_IN; i++) {
    f0[i] = pol_amortie48_mu[i];
    f1[i] = pol_amortie48_mu[i] + 0.5f * pol_amortie48_sig[i] * ((i & 1) ? -1.f : 1.f);
  }
  politique_amortie48(f0, o0);
  politique_amortie48(f1, o1);

  String j = "{\"banc\":\"esp32_bench\",\"version\":1,";
  j += "\"carte\":\"" BANC_CARTE "\",\"puce\":\"" + String(ESP.getChipModel()) + "\",\"revision\":" +
       String(ESP.getChipRevision()) + ",\"freq_mhz\":" + String(getCpuFrequencyMhz()) +
       ",\"psram_octets\":" + String(ESP.getPsramSize()) + ",\"flash_octets\":" + String(ESP.getFlashChipSize()) +
       ",\"idf\":\"" + String(esp_get_idf_version()) + "\",\"drapeaux\":\"" BANC_DRAPEAUX "\",\"tour\":" +
       String(tour++) + ",";
  j += jstats("politique_amortie48", sp, N_APPELS, flop_pol);
  j += jstats("gemv64", s64, N_APPELS, 2.0 * 64 * 64);
  j += jstats("gemv128", s128, 2000, 2.0 * 128 * 128);
  j += jstats("matmul16", sm, N_APPELS, 2.0 * 16 * 16 * 16);
  j += jstats("riccati_nx16_nu4_N20", sr, 1000, (double)flop_riccati());
  char b[300];
  snprintf(b, sizeof b, "\"verif\":{\"sortie_mu\":[%.7g,%.7g,%.7g],\"sortie_mu_pm_demi_sigma\":[%.7g,%.7g,%.7g]},",
           o0[0], o0[1], o0[2], o1[0], o1[1], o1[2]);
  j += b;
  j += "\"puits\":" + String(isfinite(puits) ? (float)puits : 0.f, 3) + "}";
  Serial.println(j);
  delay(15000);
}
