#define _GNU_SOURCE

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <dlfcn.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/resource.h>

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

typedef struct {
    unsigned char *mapping;
    unsigned char *usable;
    unsigned char *data;
    size_t total;
    size_t usable_size;
    size_t bytes;
    MemRef descriptor;
} Guarded;

static _Noreturn void die(const char *message)
{
    fprintf(stderr, "%s\n", message);
    exit(4);
}

static Guarded allocate_guarded(
    size_t n,
    size_t width,
    int right
)
{
    Guarded result = {0};

    long page_value = sysconf(_SC_PAGESIZE);

    if (page_value <= 0)
        die("PAGE_SIZE_ERROR");

    size_t page = (size_t)page_value;

    if (n > SIZE_MAX / width)
        die("SIZE_OVERFLOW");

    size_t bytes = n * width;

    if (bytes > SIZE_MAX - 3 * page)
        die("MAPPING_OVERFLOW");

    size_t usable =
        bytes == 0
        ? page
        : ((bytes + page - 1) / page) * page;

    size_t total = usable + 2 * page;

    unsigned char *mapping = mmap(
        NULL,
        total,
        PROT_NONE,
        MAP_PRIVATE | MAP_ANONYMOUS,
        -1,
        0
    );

    if (mapping == MAP_FAILED)
        die("MMAP_FAILED");

    unsigned char *body = mapping + page;

    if (mprotect(
        body,
        usable,
        PROT_READ | PROT_WRITE
    ) != 0)
        die("MPROTECT_FAILED");

    memset(body, 0xA5, usable);

    unsigned char *data = right
        ? body + usable - bytes
        : body;

    result.mapping = mapping;
    result.usable = body;
    result.data = data;
    result.total = total;
    result.usable_size = usable;
    result.bytes = bytes;

    result.descriptor.allocated = data;
    result.descriptor.aligned = data;
    result.descriptor.offset = 0;
    result.descriptor.sizes[0] = (int64_t)n;
    result.descriptor.strides[0] = 1;

    return result;
}

static void readonly(Guarded *a)
{
    if (mprotect(
        a->usable,
        a->usable_size,
        PROT_READ
    ) != 0)
        die("READONLY_FAILED");
}

static void release(Guarded *a)
{
    if (munmap(a->mapping, a->total) != 0)
        die("MUNMAP_FAILED");
}

static void check_padding(Guarded *a)
{
    for (size_t i = 0; i < a->usable_size; ++i) {

        unsigned char *p = a->usable + i;

        if (
            p >= a->data &&
            p < a->data + a->bytes
        )
            continue;

        if (*p != 0xA5)
            die("PADDING_CORRUPTION");
    }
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

static void store(
    Guarded *a,
    size_t index,
    size_t width,
    uint64_t value
)
{
    if (width == 4) {
        uint32_t v = (uint32_t)value;

        memcpy(
            a->data + index * width,
            &v,
            width
        );
    } else {
        memcpy(
            a->data + index * width,
            &value,
            width
        );
    }
}

static uint64_t load(
    Guarded *a,
    size_t index,
    size_t width
)
{
    if (width == 4) {
        uint32_t result;

        memcpy(
            &result,
            a->data + index * width,
            width
        );

        return result;
    }

    uint64_t result;

    memcpy(
        &result,
        a->data + index * width,
        width
    );

    return result;
}

static int guard_canary(const char *mode)
{
    Guarded a = allocate_guarded(8, 4, 1);

    volatile unsigned char *p = a.data;

    if (strcmp(mode, "read_oob") == 0) {

        volatile unsigned char value =
            p[a.bytes];

        return value;
    }

    if (strcmp(mode, "write_oob") == 0) {
        p[a.bytes] = 17;
        return 0;
    }

    if (strcmp(mode, "readonly_write") == 0) {

        readonly(&a);

        p[0] = 17;

        return 0;
    }

    if (strcmp(mode, "read_before") == 0) {

        Guarded b = allocate_guarded(8, 4, 0);

        volatile unsigned char *q = b.data;

        volatile unsigned char value = q[-1];

        return value;
    }

    die("UNKNOWN_CANARY");

    return 4;
}

int main(int argc, char **argv)
{
    struct rlimit limit = {0, 0};

    setrlimit(RLIMIT_CORE, &limit);

    if (
        argc == 3 &&
        strcmp(argv[1], "canary") == 0
    )
        return guard_canary(argv[2]);

    if (argc != 5)
        die("INVALID_ARGUMENT_COUNT");

    const char *library = argv[1];
    const char *mode = argv[2];

    char *end = NULL;

    errno = 0;

    unsigned long long parsed =
        strtoull(argv[3], &end, 10);

    if (errno || !end || *end)
        die("INVALID_SIZE");

    if (parsed > 10000000ULL)
        die("SIZE_LIMIT");

    size_t n = (size_t)parsed;

    int right;

    if (strcmp(argv[4], "right") == 0)
        right = 1;
    else if (strcmp(argv[4], "left") == 0)
        right = 0;
    else
        die("INVALID_ALIGNMENT_MODE");

    size_t width;

    if (strcmp(mode, "array64") == 0)
        width = 8;
    else if (strcmp(mode, "vector32") == 0)
        width = 4;
    else
        die("INVALID_KERNEL_MODE");

    void *handle = dlopen(
        library,
        RTLD_NOW | RTLD_LOCAL
    );

    if (!handle)
        die(dlerror());

    kernel_t kernel = (kernel_t)dlsym(
        handle,
        "_mlir_ciface_kernel"
    );

    if (!kernel)
        die("MISSING_KERNEL_SYMBOL");

    Guarded x = allocate_guarded(n, width, right);
    Guarded y = allocate_guarded(n, width, right);
    Guarded z = allocate_guarded(n, width, right);
    Guarded r = allocate_guarded(n, width, right);

    uint64_t state = 0x123456789abcdefULL;

    for (size_t i = 0; i < n; ++i) {

        store(&x, i, width, next_random(&state));
        store(&y, i, width, next_random(&state));
        store(&z, i, width, next_random(&state));

        store(&r, i, width, 0xDEADBEEF);
    }

    readonly(&x);
    readonly(&y);
    readonly(&z);

    kernel(
        &x.descriptor,
        &y.descriptor,
        &z.descriptor,
        &r.descriptor
    );

    for (size_t i = 0; i < n; ++i) {

        uint64_t a = load(&x, i, width);
        uint64_t b = load(&y, i, width);
        uint64_t c = load(&z, i, width);

        uint64_t expected;

        if (width == 8)
            expected = a + b * c;
        else
            expected = (uint32_t)(b + c);

        uint64_t actual = load(
            &r, i, width
        );

        if (expected != actual) {

            fprintf(
                stderr,
                "NATIVE_MISMATCH:%zu\n",
                i
            );

            return 5;
        }
    }

    check_padding(&x);
    check_padding(&y);
    check_padding(&z);
    check_padding(&r);

    release(&x);
    release(&y);
    release(&z);
    release(&r);

    dlclose(handle);

    printf(
        "PASS mode=%s size=%zu alignment=%s\n",
        mode,
        n,
        right ? "right" : "left"
    );

    return 0;
}
