/* NMPC du pendule RL en C pur (portage de ../nmpc/nmpc.py, classe Nmpc) — 15/11/2026.
 *
 * Observateur (modèle exact 10 ms, gains de Kalman stationnaires, accélération parasite d), prédiction sur le retard
 * (état en k+2+n avec les commandes déjà envoyées), coup de démarrage, anti-blocage, deux jeux de poids (loin / près),
 * démarrage à chaud (trajectoire décalée de 10 ms, grille non uniforme), départ à froid (déroulé LQR + itérations),
 * échec du QP → commande précédente.
 * RTI découpé (split=1) : nmpc_preparer() fait la phase de préparation (linéarisation, condensation) pendant l'attente
 * du pas suivant ; nmpc_step() ne fait plus que l'observateur, la prédiction et la phase de rétroaction (QP).
 * Compilé avec le code acados généré (build/<nom>/) : voir Makefile. Interface ctypes : nmpc_c.py.
 */
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>
#include "solveur.h"
#include "F_obs.h"
#include "acados_c/ocp_nlp_interface.h"

#define TS 0.01
#define NMAX 64
#define NRMAX 40

typedef struct {
    int N, n_fin, nr, gaz_seul, n_froid, max_iter, d_estime, split;
    double phi_max, g_max, g_ref, g_dem, E_dem, b0, b1, w_E, w_E_loin, E_ref, w_a, w_a_loin, w_v, w_v_loin, w02;
    double La[3], Lp[2], ts[NMAX], tn[NMAX + 1];
} cfg_t;

static cfg_t C;
static capsule_t *cap = NULL;
static ocp_nlp_config *nc; static ocp_nlp_dims *nd; static ocp_nlp_in *ni; static ocp_nlp_out *no; static ocp_nlp_solver *ns; static void *nopts;

static double xh[5]; static int xh_ok; static double dpar;
static double hist[NRMAX + 1][2];       /* commandes envoyées, plus récente en dernier (longueur nr+1) */
static double xs[NMAX + 1][6], us[NMAX][2]; static int xs_ok;
static int loin, immobile, prepare; static double t_force, tt0;
static double par_prep[16];             /* paramètres utilisés à la préparation */
static int loin_prep;
static int decal = 1;                   /* décalage du démarrage à chaud (pas de 10 ms) */
int nmpc_dbg = 0;

/* tampons CasADi */
static const double *f_arg[8]; static double *f_res[4]; static long long f_iw[64]; static double *f_w = NULL;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static double wrap(double x) { double y = fmod(x + M_PI, 2 * M_PI); if (y < 0) y += 2 * M_PI; return y - M_PI; }
static double clip(double x, double a, double b) { return x < a ? a : (x > b ? b : x); }
static double sgn(double x) { return (x > 0) - (x < 0); }

static void F(const double *x, double u0, double u1, double d, double *y) {
    double u[2] = {u0, u1}, p[3] = {d, 1.0, 11.7};
    f_arg[0] = x; f_arg[1] = u; f_arg[2] = p; f_res[0] = y;
    nmpc_F_obs(f_arg, f_res, (casadi_int *)f_iw, f_w, 0);
}

double nmpc_tss_c(double g) {
    double r; f_arg[0] = &g; f_res[0] = &r; nmpc_tss(f_arg, f_res, (casadi_int *)f_iw, f_w, 0); return r;
}

void nmpc_reset(double g_init, double tt_init) {
    double ph0 = C.gaz_seul ? M_PI / 2 : 0.0;
    for (int i = 0; i <= C.nr; i++) { hist[i][0] = ph0; hist[i][1] = g_init; }
    tt0 = tt_init < 0 ? nmpc_tss_c(g_init) : tt_init;
    xh_ok = 0; dpar = 0; xs_ok = 0; loin = 1; immobile = 0; t_force = -1.0; prepare = 0;
}

/* nombres dénormalisés → 0 (FTZ/DAZ) : sans cela, certaines factorisations de HPIPM/BLASFEO deviennent ~100× plus
   lentes (décisions de plusieurs secondes observées sur x86) */
static void ftz(void) {
#if defined(__x86_64__)
    unsigned int m; __asm__ volatile("stmxcsr %0" : "=m"(m)); m |= 0x8040; __asm__ volatile("ldmxcsr %0" : : "m"(m));
#elif defined(__aarch64__)
    unsigned long f; __asm__ volatile("mrs %0, fpcr" : "=r"(f)); f |= (1UL << 24); __asm__ volatile("msr fpcr, %0" : : "r"(f));
#endif
}

int nmpc_init(const double *c, int nc_) {
    (void)nc_;
    ftz();
    C.N = (int)c[0]; C.n_fin = (int)c[1]; C.nr = (int)c[2]; C.gaz_seul = (int)c[3]; C.n_froid = (int)c[4];
    C.max_iter = (int)c[5]; C.phi_max = c[6]; C.g_max = c[7]; C.g_ref = c[8]; C.g_dem = c[9]; C.E_dem = c[10];
    C.b0 = c[11]; C.b1 = c[12]; C.w_E = c[13]; C.w_E_loin = c[14]; C.E_ref = c[15]; C.w_a = c[16]; C.w_a_loin = c[17];
    C.w_v = c[18]; C.w_v_loin = c[19]; C.w02 = c[20]; C.d_estime = (int)c[21];
    for (int i = 0; i < 3; i++) C.La[i] = c[22 + i];
    C.Lp[0] = c[25]; C.Lp[1] = c[26]; C.split = (int)c[27];
    if (C.N > NMAX || C.nr > NRMAX) return -10;
    C.tn[0] = 0;
    for (int i = 0; i < C.N; i++) { C.ts[i] = c[28 + i]; C.tn[i + 1] = C.tn[i] + C.ts[i]; }
    casadi_int a, r, iw, w, a2, r2, iw2, w2;
    nmpc_F_obs_work(&a, &r, &iw, &w); nmpc_tss_work(&a2, &r2, &iw2, &w2);
    if (w2 > w) w = w2;
    if (iw > 64 || iw2 > 64 || a > 8 || r > 4) return -11;
    f_w = (double *)malloc(sizeof(double) * (w + 8));
    if (!cap) {
        cap = S_PREF(acados_create_capsule)();
        int st = S_PREF(acados_create)(cap);
        if (st) return st;
    }
    nc = S_PREF(acados_get_nlp_config)(cap); nd = S_PREF(acados_get_nlp_dims)(cap); ni = S_PREF(acados_get_nlp_in)(cap);
    no = S_PREF(acados_get_nlp_out)(cap); ns = S_PREF(acados_get_nlp_solver)(cap); nopts = S_PREF(acados_get_nlp_opts)(cap);
    nmpc_reset(0.0, -1.0);
    return 0;
}

/* mode déporté : nombre de pas prédits (historique géré de l'extérieur), décalage entre deux décisions,
   propagation de l'observateur sans mesure (paquet perdu) */
int nmpc_set_nr(int n) { if (n < 0 || n > NRMAX) return -1; C.nr = n; return 0; }
void nmpc_set_shift(int n) { decal = n < 1 ? 1 : n; }
void nmpc_propager(void) { double x[5]; if (!xh_ok) return; F(xh, hist[0][0], hist[0][1], dpar, x); memcpy(xh, x, sizeof x); }

void nmpc_forcer(double u, double g) { hist[C.nr][0] = u; hist[C.nr][1] = g; prepare = 0; }
void nmpc_set_hist(const double *h) { for (int i = 0; i <= C.nr; i++) { hist[i][0] = h[2 * i]; hist[i][1] = h[2 * i + 1]; } }
void nmpc_push(double u, double g) {
    for (int i = 0; i < C.nr; i++) { hist[i][0] = hist[i + 1][0]; hist[i][1] = hist[i + 1][1]; }
    hist[C.nr][0] = u; hist[C.nr][1] = g;
}
double nmpc_d(void) { return dpar; }
void nmpc_etat(double *x) { for (int i = 0; i < 5; i++) x[i] = xh[i]; x[5] = dpar; }

void nmpc_observe(const double *m) {
    if (!xh_ok) { xh[0] = m[0]; xh[1] = m[1]; xh[2] = m[2]; xh[3] = m[3]; xh[4] = tt0; xh_ok = 1; return; }
    double x[5];
    F(xh, hist[0][0], hist[0][1], dpar, x);              /* commande effective du dernier intervalle : hist[-1-nr] */
    double ea = m[0] - x[0], ep = m[2] - x[2];
    x[0] += C.La[0] * ea; x[1] += C.La[1] * ea;
    if (C.d_estime) dpar = clip(dpar + C.La[2] * ea, -5.0, 5.0);
    x[2] += C.Lp[0] * ep; x[3] += C.Lp[1] * ep;
    memcpy(xh, x, sizeof x);
}

static void predire(double *x) {
    double y[5]; memcpy(x, xh, 5 * sizeof(double));
    for (int j = 0; j < C.nr; j++) { F(x, hist[1 + j][0], hist[1 + j][1], dpar, y); memcpy(x, y, sizeof y); }
}

static double interp(double t, const double *tg, int n, const double *v, int stride) {
    if (t <= tg[0]) return v[0];
    if (t >= tg[n - 1]) return v[(n - 1) * stride];
    int i = 0; while (i < n - 2 && tg[i + 1] < t) i++;
    double a = (t - tg[i]) / (tg[i + 1] - tg[i]);
    return (1 - a) * v[i * stride] + a * v[(i + 1) * stride];
}

static void set_xu(int i, const double *x) { ocp_nlp_out_set(nc, nd, no, ni, i, "x", (void *)x); }
static void set_u(int i, const double *u) { ocp_nlp_out_set(nc, nd, no, ni, i, "u", (void *)u); }

/* initialisation : trajectoire précédente décalée de 10 ms (x0 = NULL : X[0] décalé aussi), sinon froid */
static void chaud(const double *x0) {
    int N = C.N;
    if (!xs_ok) {
        if (!C.gaz_seul && fabs(wrap(x0[0] - M_PI)) < 40 * M_PI / 180) {
            const double K[3] = {-5.82, -1.11, 0.057};
            double x[5], y[5], u = x0[2], g = x0[5], X[6], U[2];
            memcpy(x, x0, sizeof x); set_xu(0, x0);
            for (int i = 0; i < N; i++) {
                int n = (int)lround(C.ts[i] / TS);
                u = clip(-(K[0] * wrap(x[0] - M_PI) + K[1] * x[1] + K[2] * u), -C.phi_max, C.phi_max);
                for (int k = 0; k < n; k++) { F(x, u, g, dpar, y); memcpy(x, y, sizeof y); }
                U[0] = u; U[1] = 0; set_u(i, U);
                memcpy(X, x, sizeof x); X[5] = g; set_xu(i + 1, X);
            }
            return;
        }
        double U[2] = {x0[2], 0.0};
        for (int i = 0; i <= N; i++) set_xu(i, x0);
        for (int i = 0; i < N; i++) set_u(i, U);
        return;
    }
    double X[6], U[2];
    for (int i = 0; i <= N; i++) {
        double t = C.tn[i] + decal * TS;
        for (int j = 0; j < 6; j++) X[j] = interp(t, C.tn, N + 1, &xs[0][j], 6);
        if (i == 0 && x0) memcpy(X, x0, sizeof X);
        set_xu(i, X);
        if (i < N) { for (int j = 0; j < 2; j++) U[j] = interp(t, C.tn, N, &us[0][j], 2); set_u(i, U); }
    }
}

static void lire(int *ok) {
    int N = C.N;
    for (int i = 0; i <= N; i++) ocp_nlp_out_get(nc, nd, no, i, "x", xs[i]);
    for (int i = 0; i < N; i++) ocp_nlp_out_get(nc, nd, no, i, "u", us[i]);
    *ok = 1;
    for (int i = 0; i <= N && *ok; i++) for (int j = 0; j < 6; j++) if (!isfinite(xs[i][j])) { *ok = 0; break; }
    for (int i = 0; i < N && *ok; i++) for (int j = 0; j < 2; j++) if (!isfinite(us[i][j])) { *ok = 0; break; }
}

static void parametres(int lo, double dref, double *par) {
    double p[9] = {dpar, 1.0, 11.7, dref, lo ? C.w_E_loin : C.w_E, lo ? C.E_ref : 1.0, C.g_ref, lo ? C.w_a_loin : C.w_a, lo ? C.w_v_loin : C.w_v};
    if (!C.d_estime) p[0] = 0.0;
    memcpy(par, p, sizeof p);
    for (int i = 0; i <= C.N; i++) S_PREF(acados_update_params)(cap, i, p, S_NP);
}

static int rti(int phase) {
    ocp_nlp_solver_opts_set(nc, nopts, "rti_phase", &phase);
    return S_PREF(acados_solve)(cap);
}

/* décision (sans toucher à l'historique). out : 0 φ_cmd, 1 gaz, 2 statut, 3 t_solveur (s), 4 genre (0 complet,
   1 rétroaction seule, 2 coup de démarrage, 3 échec), 5 loin, 6 d, 7 temps acados interne (s), 8..13 x0 prédit */
void nmpc_decide(double t, double dref, double *out) {
    double x5[5], x0[6];
    predire(x5);
    double E = (0.5 * x5[1] * x5[1] + C.w02 * (1 - cos(x5[0]))) / (2 * C.w02);
    int far = fabs(wrap(x5[0] - M_PI)) > C.b1;
    immobile = (far && fabs(x5[1]) < 0.5 && E < 0.8) ? immobile + 1 : 0;
    if (immobile >= 30) { t_force = t + 1.0; immobile = 0; }
    memset(out, 0, 14 * sizeof(double));
    out[6] = dpar;
    if (E < C.E_dem || t < t_force) {
        double phic, g;
        if (C.gaz_seul) { phic = M_PI / 2; g = x5[1] < 0.05 ? C.g_ref : 0.0; }
        else {
            double ph = fmin(C.phi_max, 60 * M_PI / 180);
            phic = fabs(x5[1]) > 0.05 ? -ph * sgn(x5[1]) : ph; g = C.g_dem > 0 ? C.g_dem : C.g_ref;
        }
        g = clip(g, hist[C.nr][1] - 0.15, hist[C.nr][1] + 0.05);
        xs_ok = 0; prepare = 0;
        out[0] = phic; out[1] = g; out[2] = -1; out[4] = 2; out[5] = loin;
        return;
    }
    x5[0] = M_PI + dref + wrap(x5[0] - M_PI - dref);
    memcpy(x0, x5, sizeof x5); x0[5] = hist[C.nr][1];
    for (int j = 0; j < 6; j++) out[8 + j] = x0[j];
    if (xs_ok && fabs(x0[0] - xs[1][0]) > M_PI) { xs_ok = 0; prepare = 0; }
    double ec = fabs(x0[0] - M_PI - dref);
    if (loin && ec < C.b0) loin = 0;
    else if (!loin && ec > C.b1) loin = 1;
    double par[9];
    int st, genre;
    double ts0 = now();
    if (C.split && prepare && xs_ok && loin == loin_prep) {
        /* rétroaction seule : la linéarisation a été faite autour de la trajectoire décalée (nmpc_preparer) */
        ocp_nlp_constraints_model_set(nc, nd, ni, no, 0, "lbx", x0);
        ocp_nlp_constraints_model_set(nc, nd, ni, no, 0, "ubx", x0);
        if (nmpc_dbg == 1) { chaud(x0); rti(1); }
        if (nmpc_dbg == 2) { parametres(loin, dref, par); chaud(NULL); rti(1); }
        st = rti(2); genre = 1;
    } else {
        int froid = !xs_ok;
        parametres(loin, dref, par);
        chaud(x0);
        ocp_nlp_constraints_model_set(nc, nd, ni, no, 0, "lbx", x0);
        ocp_nlp_constraints_model_set(nc, nd, ni, no, 0, "ubx", x0);
        st = rti(0); genre = 0;
        if (froid && C.max_iter == 1)
            for (int k = 0; k < C.n_froid; k++) { if (st != 0 && st != 2) break; st = rti(0); }
    }
    prepare = 0;
    out[3] = now() - ts0;
    double tt; ocp_nlp_get(ns, "time_tot", &tt); out[7] = tt;
    int ok = 0;
    double phic, g;
    if (st == 0 || st == 2) lire(&ok);
    if (ok) { xs_ok = 1; phic = us[0][0]; g = xs[0][5] + TS * us[0][1]; }
    else { xs_ok = 0; phic = hist[C.nr][0]; g = hist[C.nr][1]; genre += 10; S_PREF(acados_reset)(cap, 1, 0, 0, 0); }
    if (C.gaz_seul) phic = M_PI / 2; else phic = clip(phic, -C.phi_max, C.phi_max);
    g = clip(g, 0.0, C.g_max);
    out[0] = phic; out[1] = g; out[2] = st; out[4] = genre; out[5] = loin;
}

/* préparation du pas suivant (RTI découpé) : à appeler après l'envoi de la commande. Renvoie la durée (s). */
double nmpc_preparer(double dref) {
    if (!C.split || !xs_ok) { prepare = 0; return 0.0; }
    double t0 = now(), par[9];
    parametres(loin, dref, par); loin_prep = loin;
    chaud(NULL);
    rti(1);
    prepare = 1;
    return now() - t0;
}

/* plan à 10 ms (relais) : n commandes (φ_cmd, gaz) à partir du tick de la décision */
int nmpc_plan(double *cmds, int n) {
    if (!xs_ok) return 0;
    for (int j = 0; j < n; j++) {
        double t = j * TS;
        if (t >= C.tn[C.N] - 1e-9) return j;
        int i = 0; while (i < C.N - 1 && C.tn[i + 1] <= t + 1e-9) i++;     /* borne : arrondis de la grille (aarch64) */
        double g = interp(t, C.tn, C.N + 1, &xs[0][5], 6) + TS * us[i][1];
        cmds[2 * j] = C.gaz_seul ? M_PI / 2 : clip(us[i][0], -C.phi_max, C.phi_max);
        cmds[2 * j + 1] = clip(g, 0.0, C.g_max);
    }
    return n;
}

/* pas complet : observateur, décision, historique. Renvoie dans out (cf. nmpc_decide) ; out[14] = temps total (s) */
void nmpc_step(double t, const double *m, double dref, double *out) {
    double t0 = now();
    nmpc_observe(m);
    nmpc_decide(t, dref, out);
    nmpc_push(out[0], out[1]);
    out[14] = now() - t0;
}

/* statistiques acados du dernier appel : time_tot, time_lin, time_sim, time_qp, time_qp_solver_call, time_reg, qp_iter */
void nmpc_stats(double *s) {
    const char *f[6] = {"time_tot", "time_lin", "time_sim", "time_qp", "time_qp_solver_call", "time_reg"};
    for (int i = 0; i < 6; i++) ocp_nlp_get(ns, f[i], &s[i]);
    int it = 0; ocp_nlp_get(ns, "qp_iter", &it); s[6] = it;
}

/* diagnostic : SIGUSR1 → pile d'appels native sur stderr (sans débogueur sur la cible) */
#include <execinfo.h>
#include <signal.h>
#include <unistd.h>
static void pile(int s) { (void)s; void *b[64]; int n = backtrace(b, 64); backtrace_symbols_fd(b, n, 2); }
void nmpc_diag(void) { signal(SIGUSR1, pile); }
