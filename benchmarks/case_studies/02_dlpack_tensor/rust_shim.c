#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>

typedef struct { int32_t device_type; int32_t device_id; } DLDevice;
typedef struct { uint8_t code; uint8_t bits; uint16_t lanes; } DLDataType;
typedef struct {
    void *data;
    DLDevice device;
    int32_t ndim;
    DLDataType dtype;
    int64_t *shape;
    int64_t *strides;
    uint64_t byte_offset;
} DLTensor;
typedef struct DLManagedTensor {
    DLTensor dl_tensor;
    void *manager_ctx;
    void (*deleter)(struct DLManagedTensor *);
} DLManagedTensor;

extern double rust_dlpack_norm_stats(const double *data, int64_t n);
extern void rust_normalize_and_smooth(const double *src, double *dst, int64_t n, double mean, double inv_std);

static PyObject *py_rust_dlpack_norm_stats(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *obj = NULL;
    long long n = 0;
    if (!PyArg_ParseTuple(args, "OL", &obj, &n)) return NULL;
    PyObject *cap = PyCapsule_CheckExact(obj) ? (Py_INCREF(obj), obj) : PyObject_CallMethod(obj, "__dlpack__", NULL);
    if (!cap) return NULL;
    DLManagedTensor *m = (DLManagedTensor *)PyCapsule_GetPointer(cap, "dltensor");
    if (!m) { Py_DECREF(cap); return NULL; }
    PyCapsule_SetName(cap, "used_dltensor");
    PyCapsule_SetDestructor(cap, NULL);
    Py_DECREF(cap);
    const double *p = (const double *)((const uint8_t *)m->dl_tensor.data + m->dl_tensor.byte_offset);
    double out = 0.0;
    Py_BEGIN_ALLOW_THREADS
    out = rust_dlpack_norm_stats(p, (int64_t)n);
    Py_END_ALLOW_THREADS
    if (m->deleter) m->deleter(m);
    return PyFloat_FromDouble(out);
}

static PyObject *py_rust_normalize_and_smooth(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *so = NULL, *do_ = NULL;
    long long n = 0;
    double mean = 0.0, inv_std = 0.0;
    if (!PyArg_ParseTuple(args, "OOLdd", &so, &do_, &n, &mean, &inv_std)) return NULL;
    Py_buffer sb = {0}, db = {0};
    if (PyObject_GetBuffer(so, &sb, PyBUF_C_CONTIGUOUS) != 0) return NULL;
    if (PyObject_GetBuffer(do_, &db, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) {
        PyBuffer_Release(&sb); return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    rust_normalize_and_smooth((const double *)sb.buf, (double *)db.buf, (int64_t)n, mean, inv_std);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&db);
    PyBuffer_Release(&sb);
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"rust_dlpack_norm_stats", py_rust_dlpack_norm_stats, METH_VARARGS, NULL},
    {"rust_normalize_and_smooth", py_rust_normalize_and_smooth, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static PyModuleDef_Slot slots[] = {
#ifdef Py_mod_gil
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL}
};

static struct PyModuleDef moddef = {
    PyModuleDef_HEAD_INIT, "rust_dlpack_ext", NULL, 0, methods, slots, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit_rust_dlpack_ext(void) {
    return PyModuleDef_Init(&moddef);
}
