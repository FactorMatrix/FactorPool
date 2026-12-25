#pragma once
#define PY_SSIZE_T_CLEAN
#include <Python.h>

// Unified C++20 native operator context for FactorPool.
// Reuses BrainTemporal, BrainCross, and CalendarState plus O(1) incremental
// ring-buffer kernels over contiguous float64 buffers across all frequencies
// and data sources.

PyObject* op_context_create(PyObject* self, PyObject* args);
PyObject* op_context_set_symbols(PyObject* self, PyObject* args);
PyObject* op_context_reset(PyObject* self, PyObject* args);
PyObject* op_context_rescale_columns(PyObject* self, PyObject* args);
PyObject* op_context_call_ts(PyObject* self, PyObject* args);
PyObject* op_context_call_cs(PyObject* self, PyObject* args);
PyObject* op_context_call_elem(PyObject* self, PyObject* args);
PyObject* op_context_stats(PyObject* self, PyObject* args);
