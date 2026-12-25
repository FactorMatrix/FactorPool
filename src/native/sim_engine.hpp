#pragma once
#include <Python.h>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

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

// Direct C++20 buffer entry points reusing the exact SimSession kernel without NumPy/Python buffers.
PyObject* fp_sim_run_buffers(
    const double* returns_data,
    const std::uint8_t* valid_mask_data,
    const std::int64_t* day_ids_data,
    std::size_t n_times,
    std::size_t n_symbols,
    const double* factor_data,
    const std::uint8_t* published_mask_data,
    const std::uint8_t* signal_mask_data,
    PyObject* cfg_obj);

PyObject* fp_sim_run_buffers_batch(
    const double* returns_data,
    const std::uint8_t* valid_mask_data,
    const std::int64_t* day_ids_data,
    std::size_t n_times,
    std::size_t n_symbols,
    const std::vector<std::pair<const double*, PyObject*>>& items,
    const std::uint8_t* published_mask_data,
    const std::uint8_t* signal_mask_data);
