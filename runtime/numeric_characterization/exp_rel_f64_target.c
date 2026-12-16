/* C22-NR: target-side sample of exp(double) on [-4, 0] (runs under qemu-user or natively on the target).
   Writes binary records (double t, double exp(t)) to stdout for a FIXED deterministic set of binary64 inputs:
   every k/1024 for k = 0..4096 (negated), and N xorshift64 inputs uniform over the binary64 grid of [-4, 0).
   The host compares each record with a rigorous interval enclosure of exp(t).
   Build: <triple>-gcc -O2 -static -ffp-contract=off exp_rel_f64_target.c -lm */
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
static void out(double t){ double e = exp(t); fwrite(&t, 8, 1, stdout); fwrite(&e, 8, 1, stdout); }
int main(int argc, char **argv){
  unsigned long n = argc > 1 ? strtoul(argv[1], 0, 10) : 131072;
  for (int k = 0; k <= 4096; ++k) out(-(double)k / 1024.0);
  uint64_t x = 0x9E3779B97F4A7C15ull;
  for (unsigned long i = 0; i < n; ++i) {
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    double t = -4.0 * (double)(x >> 11) * 0x1p-53;          /* exact: 53-bit integer times 2^-51 */
    out(t);
  }
  return 0;
}
