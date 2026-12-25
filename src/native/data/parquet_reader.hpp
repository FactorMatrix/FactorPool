#pragma once
#define PY_SSIZE_T_CLEAN
#include <Python.h>

namespace factorpool::native_data {

// Zero-copy Arrow C Data Interface columnar ingestion into C++20 NativeDataset.
// Accepts PyArrow exported ArrowArray/ArrowSchema addresses (integers) directly,
// reading int64/int32/date32 timestamps, utf8/large_utf8/dictionary symbols, and
// float64/float32 numeric columns in pure C++20 with GIL released (zero Python row loops,
// zero NumPy/Pandas, zero external C++ Arrow header dependencies).
PyObject* native_dataset_from_arrow(PyObject* self, PyObject* args, PyObject* kwargs);

// Lazily attach an additional Arrow column onto an existing NativeDataset (on-demand field loading).
PyObject* native_dataset_attach_arrow_field(PyObject* self, PyObject* args, PyObject* kwargs);

// Import a CRC32-verified FPCL binary columnar frame directly into a NativeDataset field.
PyObject* native_dataset_import_fpcl(PyObject* self, PyObject* args, PyObject* kwargs);

}  // namespace factorpool::native_data
