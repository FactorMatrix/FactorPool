#pragma once
#include <Python.h>

PyObject* sim_compute_returns(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* sim_aggregate_returns(PyObject* self, PyObject* args);
PyObject* sim_consolidate_blocks(PyObject* self, PyObject* args);
PyObject* sim_compute_adjustment(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* sim_adjust_window(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* sim_prepare_market(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* sim_run(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* sim_run_batch(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* sim_session_create(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* sim_session_step(PyObject* self, PyObject* args);
PyObject* sim_session_finalize(PyObject* self, PyObject* args);
