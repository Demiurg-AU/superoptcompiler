/* C-16: rigorous enclosure of e^t for double t in [-700, 700].
   Every operation is done in IEEE-754 round-to-nearest and its result widened outward by
   |v| 2^-52 + 2^-1074 (>= one ulp), so each interval contains the exact result of the operation on its
   exact operands. Argument reduction t = k ln2 + r with an interval ln2, Taylor degree N = 20 in interval
   Horner form, remainder |r|^(N+1)/(N+1)! e^|r| added. No library function is used for exp.
   Build: cc -O2 -ffp-contract=off -fno-fast-math -shared -fPIC rigorous_exp.c -o librigexp.so -lm */
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stddef.h>

typedef struct { double lo, hi; } iv;
static inline double dn(double v) { return v - (fabs(v) * 0x1p-52 + 0x1p-1074); }
static inline double up(double v) { return v + (fabs(v) * 0x1p-52 + 0x1p-1074); }
static inline iv iadd(iv a, iv b) { iv r = { dn(a.lo + b.lo), up(a.hi + b.hi) }; return r; }
static inline iv imul(iv a, iv b) {
  double p[4] = { a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi };
  iv r = { dn(p[0]), up(p[0]) };
  for (int i = 1; i < 4; i++) { double l = dn(p[i]), h = up(p[i]); if (l < r.lo) r.lo = l; if (h > r.hi) r.hi = h; }
  return r;
}
#define N 20
static iv C[N + 1];
static iv LN2 = { 0x1.62e42fefa39efp-1, 0x1.62e42fefa39f0p-1 };          /* bracket of ln2 (checked) */
/* Cody-Waite split: ln2 = LN2_HI + l, LN2_HI has 33 significant bits (k*LN2_HI exact for |k| < 2^20),
   l in [LN2_LO.lo, LN2_LO.hi] (bracket checked against 60-digit ln2 in the tests) */
static const double LN2_HI = 0x1.62e42fee00000p-1;
static iv LN2_LO = { 0x1.a39ef35793c76p-33, 0x1.a39ef35793c77p-33 };
static double INVFACT_UP_N1;            /* upper bound of 1/(N+1)! */
static int ready = 0;
static void init(void) {
  C[0].lo = C[0].hi = 1.0;
  for (int j = 1; j <= N; j++) { C[j].lo = dn(C[j - 1].lo / j); C[j].hi = up(C[j - 1].hi / j); }
  INVFACT_UP_N1 = up(C[N].hi / (N + 1));
  ready = 1;
}
int rig_ln2(double *lo, double *hi) { *lo = LN2.lo; *hi = LN2.hi; return 0; }
int rig_ln2_split(double *h, double *lo, double *hi) { *h = LN2_HI; *lo = LN2_LO.lo; *hi = LN2_LO.hi; return 0; }

/* returns 0 on success, -1 outside [-700, 700] or NaN */
int exp_enclose(double t, double *lo, double *hi) {
  if (!ready) init();
  if (!(t >= -700.0 && t <= 700.0)) return -1;
  double k = nearbyint(t * 1.4426950408889634);
  iv K = { k, k };
  double kh = k * LN2_HI;                                       /* exact */
  double r0 = t - kh;
  iv R0 = { dn(r0), up(r0) };
  iv kl = imul(K, LN2_LO);
  iv R = { dn(R0.lo - kl.hi), up(R0.hi - kl.lo) };
  iv P = C[N];
  for (int j = N - 1; j >= 0; j--) P = iadd(imul(P, R), C[j]);
  double rm = fmax(fabs(R.lo), fabs(R.hi));
  if (rm > 0.36) return -1;              /* reduction must give |r| <= ln2/2 + tiny */
  double pw = 1.0;
  for (int j = 0; j <= N; j++) pw = up(pw * rm);               /* rm^(N+1) upward */
  double rem = up(up(pw * INVFACT_UP_N1) * 1.44);              /* e^0.36 < 1.44 */
  P.lo = dn(P.lo - rem); P.hi = up(P.hi + rem);
  if (P.lo <= 0) return -1;
  *lo = ldexp(P.lo, (int)k); *hi = ldexp(P.hi, (int)k);       /* exact scaling in the normal range */
  return 0;
}

static inline double relerr_up(double v, double L, double H) {
  double a = up(v - L), b = up(H - v);
  double num = a > b ? a : b;
  if (num < 0) num = 0;
  return up(num / L);
}

/* glibc expf over every binary32 t in [lo, hi] (lo <= hi, same sign or one of them 0) */
int expf_exhaustive_rig(float lo, float hi, double *maxrel, float *at, uint64_t *count) {
  double w = 0; float wat = 0; uint64_t n = 0;
  for (uint64_t b = 0; b <= 0xFFFFFFFFu; ++b) {
    uint32_t u = (uint32_t)b; float t; memcpy(&t, &u, 4);
    if (!(t >= lo && t <= hi)) continue;
    double L, H;
    if (exp_enclose((double)t, &L, &H)) return -1;
    double r = relerr_up((double)expf(t), L, H);
    if (r > w) { w = r; wat = t; }
    n++;
  }
  *maxrel = w; *at = wat; *count = n;
  return 0;
}

/* values v[i] claimed for e^t[i] (e.g. numpy float32 exp): rigorous max relative error */
int check_values_f32(const float *t, const float *v, size_t n, double *maxrel, size_t *idx) {
  double w = 0; size_t wi = 0;
  for (size_t i = 0; i < n; i++) {
    double L, H;
    if (exp_enclose((double)t[i], &L, &H)) return -1;
    double r = relerr_up((double)v[i], L, H);
    if (r > w) { w = r; wi = i; }
  }
  *maxrel = w; *idx = wi;
  return 0;
}

/* midpoint of the enclosure and the rigorous relative half-width (max over the batch) */
int exp_mid(const double *t, double *out, size_t n, double *max_rel_halfwidth) {
  double w = 0;
  for (size_t i = 0; i < n; i++) {
    double L, H;
    if (exp_enclose(t[i], &L, &H)) return -1;
    double m = 0.5 * L + 0.5 * H;
    out[i] = m;
    double r = relerr_up(m, L, H);
    if (r > w) w = r;
  }
  *max_rel_halfwidth = w;
  return 0;
}
