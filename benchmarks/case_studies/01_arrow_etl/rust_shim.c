#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>

typedef struct ArrowArray {
    int64_t length;
    int64_t null_count;
    int64_t offset;
    int64_t n_buffers;
    int64_t n_children;
    const void **buffers;
    struct ArrowArray **children;
    struct ArrowArray *dictionary;
    void (*release)(struct ArrowArray *);
    void *private_data;
} ArrowArray;

extern double rust_arrow_etl_batch(const double *price, const double *qty, const double *disc, int64_t n, double min_price);

static int unwrap_arr(PyObject *obj, ArrowArray **out_arr, PyObject **out_keep) {
    PyObject *cap = NULL;
    if (PyCapsule_CheckExact(obj)) {
        Py_INCREF(obj);
        cap = obj;
    } else if (PyObject_HasAttrString(obj, "__arrow_c_array__")) {
        PyObject *tup = PyObject_CallMethod(obj, "__arrow_c_array__", NULL);
        if (!tup) return -1;
        cap = PyTuple_GET_ITEM(tup, 1);
        Py_INCREF(cap);
        Py_DECREF(tup);
    } else {
        PyErr_SetString(PyExc_TypeError, "expected __arrow_c_array__ or arrow_array PyCapsule");
        return -1;
    }
    ArrowArray *arr = (ArrowArray *)PyCapsule_GetPointer(cap, "arrow_array");
    if (!arr) { Py_DECREF(cap); return -1; }
    *out_arr = arr;
    *out_keep = cap;
    return 0;
}

static PyObject *py_rust_arrow_etl_batch(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *po = NULL, *qo = NULL, *do_ = NULL;
    long long n = 0;
    double min_price = 0.0;
    if (!PyArg_ParseTuple(args, "OOOLd", &po, &qo, &do_, &n, &min_price)) return NULL;
    ArrowArray *pa = NULL, *qa = NULL, *da = NULL;
    PyObject *pk = NULL, *qk = NULL, *dk = NULL;
    if (unwrap_arr(po, &pa, &pk) != 0 || unwrap_arr(qo, &qa, &qk) != 0 || unwrap_arr(do_, &da, &dk) != 0) {
        Py_XDECREF(pk); Py_XDECREF(qk); Py_XDECREF(dk);
        return NULL;
    }
    const double *pp = (const double *)pa->buffers[1] + pa->offset;
    const double *qp = (const double *)qa->buffers[1] + qa->offset;
    const double *dp = (const double *)da->buffers[1] + da->offset;
    double out = 0.0;
    Py_BEGIN_ALLOW_THREADS
    out = rust_arrow_etl_batch(pp, qp, dp, (int64_t)n, min_price);
    Py_END_ALLOW_THREADS
    Py_DECREF(pk); Py_DECREF(qk); Py_DECREF(dk);
    return PyFloat_FromDouble(out);
}

static PyMethodDef methods[] = {
    {"rust_arrow_etl_batch", py_rust_arrow_etl_batch, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static PyModuleDef_Slot slots[] = {
#ifdef Py_mod_gil
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL}
};

static struct PyModuleDef moddef = {
    PyModuleDef_HEAD_INIT, "rust_arrow_ext", NULL, 0, methods, slots, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit_rust_arrow_ext(void) {
    return PyModuleDef_Init(&moddef);
}
