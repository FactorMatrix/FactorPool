#pragma once
#include <Python.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace fp {

struct WeightBuildResult {
  bool usable = false;
  std::size_t long_count = 0;
  std::size_t short_count = 0;
  double gross = 0.0;
  double net = 0.0;
  double unallocated_gross = 1.0;
};

// Shared C++20 Alpha target weight builder used by both alpha_targets() and sim_engine.
// Pipeline: valid/pasteurization filter -> MARKET/NONE neutralization -> L1 normalize ->
// truncation clip WITHOUT renormalizing (leaving unallocated_gross = max(0, 1 - gross)).
WeightBuildResult build_alpha_weights_row(
    const double* raw,
    const std::uint8_t* valid_mask,
    std::size_t n_symbols,
    bool pasteurize,
    bool market_neutral,
    double cap,
    std::vector<double>& out_weights,
    std::vector<std::size_t>& selected,
    std::vector<long double>& vals);

} // namespace fp

// Fixed research kernel. Python factors supply values through ordinary buffers;
// no source compilation occurs when a factor or its configuration changes.
PyObject* alpha_targets(PyObject*, PyObject*);
