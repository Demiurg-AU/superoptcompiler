#ifndef SUPEROPT_INTEROP_H
#define SUPEROPT_INTEROP_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Adapter status codes, separate from the unchanged kernel ABI. */
enum { SO_OK=0, SO_ABI=1, SO_INPUT=2, SO_VERIFY=3, SO_RUNTIME=4 };
typedef struct so_handle so_handle;
/* Caller owns path/digest strings; output handle is adapter owned until close.
 * Digest and arity are bound to kernel.h when building this adapter.
 * Python runtime/module search paths must be trusted, as for the compiler.
 * Initialization must precede application worker creation; no Py_Finalize.
 * Calls may be concurrent; close must not race with any call. */
int so_open(const char *path, const char *sha256, unsigned abi, so_handle **out);
int so_call(so_handle *handle, const uint64_t *values, size_t count, uint64_t *out);
void so_close(so_handle *handle);
#ifdef __cplusplus
}
#endif
#endif
