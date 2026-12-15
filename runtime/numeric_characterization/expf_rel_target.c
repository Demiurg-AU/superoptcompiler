/* C-08: target-side expf characterization (runs under qemu-user or natively on the target).
   mode "max": max relative error of expf vs exp((double)t) over every binary32 t in [lo, hi]   (JSON line)
   mode "sample": for every STEP-th binary32 t in [lo, hi], write (float t, double exp(t)) records to stdout, binary
   The double reference is the target's own exp(double); its accuracy is assumption A-EXP64, cross-checked on the
   host from the samples. Build: <triple>-gcc -O2 -static -ffp-contract=off expf_rel_target.c -lm */
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
static float f_of(uint32_t b){ float f; memcpy(&f, &b, 4); return f; }
int main(int argc, char **argv){
  if (argc < 4) return 2;
  float lo = strtof(argv[2], 0), hi = strtof(argv[3], 0);
  unsigned step = argc > 4 ? (unsigned)strtoul(argv[4], 0, 10) : 1024;
  int sample = strcmp(argv[1], "sample") == 0;
  double worst = 0; float at = 0; uint64_t n = 0, k = 0;
  for (uint64_t b = 0; b <= 0xFFFFFFFFu; ++b) {
    float t = f_of((uint32_t)b);
    if (!(t >= lo && t <= hi)) continue;
    n++;
    if (sample) {
      if ((k++ % step) == 0) { double E = exp((double)t); fwrite(&t, 4, 1, stdout); fwrite(&E, 8, 1, stdout); }
      continue;
    }
    float e = expf(t); double E = exp((double)t);
    double r = fabs((double)e - E) / E;
    if (r > worst) { worst = r; at = t; }
  }
  if (!sample) printf("{\"inputs\": %llu, \"max_rel_error_vs_exp_double\": %.21g, \"at\": %.9g}\n",
                      (unsigned long long)n, worst, (double)at);
  return 0;
}
