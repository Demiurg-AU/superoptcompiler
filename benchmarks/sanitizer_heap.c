#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <limits.h>
#include <dlfcn.h>
#include <sanitizer/asan_interface.h>

typedef struct {
    void *allocated;
    void *aligned;
    int64_t offset;
    int64_t sizes[1];
    int64_t strides[1];
} MemRef;

typedef void (*kernel_t)(
    MemRef *,
    MemRef *,
    MemRef *,
    MemRef *
);

typedef uint64_t (*canary_t)(uint64_t *);

static _Noreturn void die(const char *msg)
{
    fprintf(stderr, "%s\n", msg);
    exit(4);
}

static uint64_t next_random(uint64_t *state)
{
    uint64_t x = *state;

    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;

    *state = x;

    return x;
}

static MemRef make_descriptor(
    void *data,
    size_t n
)
{
    MemRef result = {
        .allocated = data,
        .aligned = data,
        .offset = 0,
        .sizes = {(int64_t)n},
        .strides = {1}
    };

    return result;
}

static void *allocate(size_t n, size_t width)
{
    if (n > SIZE_MAX / width)
        die("SIZE_OVERFLOW");

    size_t bytes = n * width;

    if (!bytes)
        bytes = 8;

    void *data = malloc(bytes);

    if (!data)
        die("ALLOCATION_FAILED");

    memset(data, 0xA5, bytes);

    if (n == 0)
        __asan_poison_memory_region(data, bytes);

    return data;
}

static void release(void *data, size_t n)
{
    if (n == 0)
        __asan_unpoison_memory_region(data, 8);

    free(data);
}

static int c_ubsan_canary(void)
{
    volatile int a = INT_MAX;
    volatile int b = 1;

    volatile int result = a + b;

    return result;
}

static int ir_asan_canary(const char *path)
{
    void *handle = dlopen(
        path, RTLD_NOW | RTLD_LOCAL
    );

    if (!handle)
        die(dlerror());

    canary_t fn = (canary_t)dlsym(
        handle, "bad_load"
    );

    if (!fn)
        die("MISSING_CANARY_SYMBOL");

    uint64_t *data = malloc(sizeof(uint64_t));

    if (!data)
        die("ALLOCATION_FAILED");

    data[0] = 123;

    volatile uint64_t result = fn(data);

    free(data);
    dlclose(handle);

    return (int)(result & 255);
}

int main(int argc, char **argv)
{
    if (
        argc == 2 &&
        strcmp(argv[1], "ubsan-canary") == 0
    )
        return c_ubsan_canary();

    if (
        argc == 3 &&
        strcmp(argv[1], "asan-ir-canary") == 0
    )
        return ir_asan_canary(argv[2]);

    if (argc != 4)
        die("INVALID_ARGUMENTS");

    const char *path = argv[1];
    const char *mode = argv[2];

    char *end = NULL;

    unsigned long long parsed =
        strtoull(argv[3], &end, 10);

    if (!end || *end || parsed > 1000000)
        die("INVALID_SIZE");

    size_t n = (size_t)parsed;

    size_t width;

    if (strcmp(mode, "array64") == 0)
        width = 8;
    else if (strcmp(mode, "vector32") == 0)
        width = 4;
    else
        die("INVALID_MODE");

    void *handle = dlopen(
        path, RTLD_NOW | RTLD_LOCAL
    );

    if (!handle)
        die(dlerror());

    kernel_t kernel = (kernel_t)dlsym(
        handle, "_mlir_ciface_kernel"
    );

    if (!kernel)
        die("MISSING_KERNEL_SYMBOL");

    void *x = allocate(n, width);
    void *y = allocate(n, width);
    void *z = allocate(n, width);
    void *r = allocate(n, width);

    uint64_t state = 0x123456789abcdefULL;

    for (size_t i = 0; i < n; ++i) {

        if (width == 8) {

            ((uint64_t *)x)[i] =
                next_random(&state);

            ((uint64_t *)y)[i] =
                next_random(&state);

            ((uint64_t *)z)[i] =
                next_random(&state);

        } else {

            ((uint32_t *)x)[i] =
                (uint32_t)next_random(&state);

            ((uint32_t *)y)[i] =
                (uint32_t)next_random(&state);

            ((uint32_t *)z)[i] =
                (uint32_t)next_random(&state);
        }
    }

    MemRef a = make_descriptor(x, n);
    MemRef b = make_descriptor(y, n);
    MemRef c = make_descriptor(z, n);
    MemRef out = make_descriptor(r, n);

    kernel(&a, &b, &c, &out);

    for (size_t i = 0; i < n; ++i) {

        if (width == 8) {

            uint64_t expected =
                ((uint64_t *)x)[i]
                + ((uint64_t *)y)[i]
                * ((uint64_t *)z)[i];

            if (((uint64_t *)r)[i] != expected)
                die("ARRAY64_MISMATCH");

        } else {

            uint32_t expected =
                ((uint32_t *)y)[i]
                + ((uint32_t *)z)[i];

            if (((uint32_t *)r)[i] != expected)
                die("VECTOR32_MISMATCH");
        }
    }

    release(x, n);
    release(y, n);
    release(z, n);
    release(r, n);

    dlclose(handle);

    printf(
        "PASS mode=%s size=%zu\n",
        mode, n
    );

    return 0;
}
