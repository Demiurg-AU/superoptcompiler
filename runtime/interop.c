/* Small CPython embedding adapter: reuse the existing sealed-snapshot loader.
 * This library is built against the generated trusted scalar kernel.h.
 * No raw dlopen of kernel paths, and no alternative integrity implementation. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdlib.h>
#include <string.h>
#include "interop.h"
#include "kernel.h"
struct so_handle { PyObject *fn; };
int so_open(const char *path,const char *digest,unsigned abi,so_handle **out) {
    if (!out) return SO_INPUT;
    *out=NULL;
    if (!path || !digest) return SO_INPUT;
    if (abi!=SUPEROPT_KERNEL_ABI_VERSION) return SO_ABI;
    if (strcmp(digest,SUPEROPT_KERNEL_SHA256)) return SO_VERIFY;
    if (!Py_IsInitialized()) { Py_Initialize(); PyEval_SaveThread(); }
    PyGILState_STATE state=PyGILState_Ensure();
    PyObject *module=PyImport_ImportModule("runtime.abi");
    PyObject *fn=module ? PyObject_CallMethod(module,"open_scalar","ssii",path,digest,SUPEROPT_KERNEL_ARGUMENT_COUNT,(int)abi) : NULL;
    Py_XDECREF(module);
    int code=SO_OK;
    if (!fn) { PyErr_Print(); code=SO_VERIFY; }
    else {
        so_handle *h=malloc(sizeof(*h));
        if (!h) { Py_DECREF(fn); code=SO_RUNTIME; }
        else { h->fn=fn; *out=h; }
    }
    PyGILState_Release(state);
    return code;
}
int so_call(so_handle *h,const uint64_t *values,size_t count,uint64_t *out) {
    if (!h || !values || !out || count!=SUPEROPT_KERNEL_ARGUMENT_COUNT) return SO_INPUT;
    PyGILState_STATE state=PyGILState_Ensure();
    PyObject *args=PyTuple_New((Py_ssize_t)count);
    if (args) for(size_t i=0;i<count;i++) {
        PyObject *v=PyLong_FromUnsignedLongLong(values[i]);
        if (!v) { Py_CLEAR(args); break; }
        PyTuple_SET_ITEM(args,(Py_ssize_t)i,v);
    }
    PyObject *value=args ? PyObject_CallObject(h->fn,args) : NULL;
    Py_XDECREF(args);
    int code=SO_RUNTIME;
    if (value) {
        uint64_t result=PyLong_AsUnsignedLongLong(value);
        if (!PyErr_Occurred()) { *out=result; code=SO_OK; }
        Py_DECREF(value);
    }
    if (PyErr_Occurred()) PyErr_Print();
    PyGILState_Release(state);
    return code;
}
void so_close(so_handle *h) {
    if (!h) return;
    PyGILState_STATE state=PyGILState_Ensure();
    Py_DECREF(h->fn); free(h);
    PyGILState_Release(state);
}
