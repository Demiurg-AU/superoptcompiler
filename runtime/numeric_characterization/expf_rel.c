/* C-03: max relative error of this machine's expf over every binary32 t in [lo, hi] vs expl.
   Build: cc -O2 expf_rel.c -lm   (no fast-math). Output: JSON line. */
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
static float f_of(uint32_t b){ float f; memcpy(&f, &b, 4); return f; }
int main(int argc, char **argv){
  float lo = strtof(argv[1], 0), hi = strtof(argv[2], 0);   /* lo <= hi <= 0 or 0 <= lo <= hi */
  long double worst = 0; float at = 0; uint64_t n = 0, inexact = 0;
  for (uint64_t b = 0; b <= 0xFFFFFFFFu; ++b) {
    float t = f_of((uint32_t)b);
    if (!(t >= lo && t <= hi)) continue;
    float e = expf(t); long double E = expl((long double)t);
    long double r = fabsl((long double)e - E) / E;
    if (r > worst) { worst = r; at = t; }
    if ((long double)e != E) inexact++;
    n++;
  }
  printf("{\"inputs\": %llu, \"max_rel_error\": %.21Lg, \"at\": %.9g, \"inexact\": %llu}\n",
         (unsigned long long)n, worst, (double)at, (unsigned long long)inexact);
  return 0;
}
