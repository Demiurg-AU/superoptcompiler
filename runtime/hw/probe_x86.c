/* PORT-01 CPU probe (x86-64).
 *
 * Built ONLY for the baseline x86-64 ISA (see runtime/hw/discovery.py:PROBE_CFLAGS):
 * no -march=tigerlake, no -march=native, no AVX flags, no LTO, no auto-vectorisation.
 * It must run without SIGILL on any x86-64 CPU, including profiles below AVX2.
 *
 * Prints raw CPUID/XGETBV registers as one JSON object. Decoding happens in Python
 * (runtime/hw/discovery.py:decode_x86) so it can be unit-tested on synthetic values.
 * XGETBV is executed only if CPUID.1:ECX.OSXSAVE[bit 27] = 1.
 */
#include <cpuid.h>
#include <stdio.h>

static void leaf(unsigned l, unsigned s, unsigned max, const char *name, int *first) {
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (l <= max) __cpuid_count(l, s, a, b, c, d);
    printf("%s\"%s\":[%u,%u,%u,%u]", *first ? "" : ",", name, a, b, c, d);
    *first = 0;
}

int main(void) {
    unsigned a, b, c, d, max_std, max_ext;
    __cpuid(0, max_std, b, c, d);
    char vendor[13];
    ((unsigned *)vendor)[0] = b; ((unsigned *)vendor)[1] = d; ((unsigned *)vendor)[2] = c;
    vendor[12] = 0;
    __cpuid(0x80000000u, max_ext, b, c, d);
    int first = 1;
    printf("{\"vendor\":\"%s\",\"max_std\":%u,\"max_ext\":%u,", vendor, max_std, max_ext);
    leaf(1, 0, max_std, "l1", &first);
    leaf(7, 0, max_std, "l7s0", &first);
    leaf(7, 1, max_std, "l7s1", &first);
    leaf(0xD, 1, max_std, "lds1", &first);
    leaf(0x24, 0, max_std, "l24", &first);   /* AVX10 version (EBX[7:0]) */
    leaf(0x80000001u, 0, max_ext, "le1", &first);
    unsigned osxsave = 0;
    if (max_std >= 1) { __cpuid(1, a, b, c, d); osxsave = (c >> 27) & 1u; }
    unsigned lo = 0, hi = 0;
    if (osxsave) {
        /* xgetbv with ecx=0, emitted as bytes so no -mxsave flag is needed */
        __asm__ volatile(".byte 0x0f,0x01,0xd0" : "=a"(lo), "=d"(hi) : "c"(0));
    }
    printf(",\"osxsave\":%u,\"xcr0\":[%u,%u]}\n", osxsave, lo, hi);
    return 0;
}
