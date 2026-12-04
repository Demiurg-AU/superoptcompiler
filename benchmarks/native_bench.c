#define _GNU_SOURCE

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <dlfcn.h>
#include <sched.h>
#include <inttypes.h>

typedef uint64_t (*kernel_fn)(uint64_t);

static volatile uint64_t sink;

static void pin_cpu(void) {
    cpu_set_t allowed;
    cpu_set_t selected;

    CPU_ZERO(&allowed);

    if (sched_getaffinity(
        0, sizeof(allowed), &allowed
    ) != 0) {
        perror("sched_getaffinity");
        exit(2);
    }

    for (int i = 0; i < CPU_SETSIZE; i++) {
        if (CPU_ISSET(i, &allowed)) {
            CPU_ZERO(&selected);
            CPU_SET(i, &selected);

            if (sched_setaffinity(
                0, sizeof(selected), &selected
            ) != 0) {
                perror("sched_setaffinity");
                exit(2);
            }

            return;
        }
    }

    exit(2);
}

static uint64_t now_ns(void) {
    struct timespec ts;

    if (clock_gettime(
        CLOCK_MONOTONIC_RAW, &ts
    ) != 0) {
        perror("clock_gettime");
        exit(2);
    }

    return (uint64_t)ts.tv_sec
        * UINT64_C(1000000000)
        + (uint64_t)ts.tv_nsec;
}

static kernel_fn load_kernel(
    const char *path
) {
    void *handle = dlopen(
        path, RTLD_NOW | RTLD_LOCAL
    );

    if (!handle) {
        fprintf(stderr, "%s\n", dlerror());
        exit(2);
    }

    dlerror();

    kernel_fn function =
        (kernel_fn)dlsym(
            handle, "superopt"
        );

    const char *error = dlerror();

    if (error || !function) {
        fprintf(stderr, "dlsym failed\n");
        exit(2);
    }

    return function;
}

__attribute__((noinline))
static uint64_t execute(
    kernel_fn function,
    uint64_t iterations,
    uint64_t seed
) {
    uint64_t x = seed;

    for (uint64_t i = 0;
         i < iterations; i++) {

        x = function(x) ^
            UINT64_C(0x9e3779b97f4a7c15);
    }

    sink = x;
    return x;
}

static uint64_t measure(
    kernel_fn function,
    uint64_t iterations,
    uint64_t seed,
    uint64_t *result
) {
    uint64_t start = now_ns();

    *result = execute(
        function, iterations, seed
    );

    return now_ns() - start;
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr,
            "usage: bench A.so B.so "
            "iterations rounds\n");
        return 2;
    }

    pin_cpu();

    kernel_fn a = load_kernel(argv[1]);
    kernel_fn b = load_kernel(argv[2]);

    uint64_t iterations =
        strtoull(argv[3], NULL, 10);

    unsigned rounds =
        (unsigned)strtoul(argv[4], NULL, 10);

    if (!iterations || !rounds)
        return 2;

    execute(a, 1000000, 123);
    execute(b, 1000000, 123);

    printf(
        "round,a_ns,b_ns,checksum,cpu\n"
    );

    for (unsigned r = 0;
         r < rounds; r++) {

        uint64_t result_a;
        uint64_t result_b;
        uint64_t elapsed_a;
        uint64_t elapsed_b;

        uint64_t seed =
            UINT64_C(20261204) + r;

        if (r % 2 == 0) {
            elapsed_a = measure(
                a, iterations, seed,
                &result_a
            );

            elapsed_b = measure(
                b, iterations, seed,
                &result_b
            );
        } else {
            elapsed_b = measure(
                b, iterations, seed,
                &result_b
            );

            elapsed_a = measure(
                a, iterations, seed,
                &result_a
            );
        }

        if (result_a != result_b) {
            fprintf(stderr,
                "CHECKSUM_MISMATCH\n");
            return 3;
        }

        printf(
            "%u,%" PRIu64 ",%" PRIu64
            ",%" PRIu64 ",%d\n",
            r,
            elapsed_a,
            elapsed_b,
            result_a,
            sched_getcpu()
        );
    }

    return 0;
}
