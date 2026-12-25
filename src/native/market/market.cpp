#include "market.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace factorpool::market {
namespace {
constexpr double missing = std::numeric_limits<double>::quiet_NaN();
bool positive(double value) { return std::isfinite(value) && value > 0; }

void validate(const Inputs& in, bool adjustment) {
  const auto rows = in.close.rows, columns = in.close.columns;
  if (columns && rows > std::numeric_limits<std::size_t>::max() / columns)
    throw std::invalid_argument("Market matrix is too large");
  const auto check = [&](const MatrixView& value) {
    if (value.rows != rows || value.columns != columns || value.values.size() != rows * columns)
      throw std::invalid_argument("Market matrix axes differ");
  };
  check(in.close); check(in.previous); check(in.volume);
  check(in.turnover); check(in.member);
  if (adjustment) check(in.suspended);
}

AdjustmentState initial_state(std::size_t columns, const AdjustmentState* source) {
  if (!source) {
    AdjustmentState result;
    result.columns = columns;
    result.last_actual_close.assign(columns, missing);
    result.cumulative.assign(columns, missing);
    result.segment.assign(columns, -1);
    return result;
  }
  if (source->columns != columns || source->last_actual_close.size() != columns ||
      source->cumulative.size() != columns || source->segment.size() != columns ||
      (source->last_date && (source->last_input.size() != columns * 6 ||
       source->last_factor.size() != columns || source->last_q.size() != columns ||
       source->last_segment.size() != columns || source->last_known.size() != columns)))
    throw std::invalid_argument("Adjustment state differs from the symbol axis");
  return *source;
}

std::vector<double> input_row(const Inputs& in, std::size_t row) {
  std::vector<double> values;
  values.reserve(in.close.columns * 6);
  for (const auto* field : {&in.close, &in.previous, &in.volume, &in.turnover, &in.member, &in.suspended}) {
    const auto first = row * field->columns;
    values.insert(values.end(), field->values.begin() + first, field->values.begin() + first + field->columns);
  }
  return values;
}
} // namespace

std::vector<double> daily_returns(const Inputs& in) {
  validate(in, false);
  std::vector<double> result(in.close.values.size(), missing);
  for (std::size_t cell = 0; cell < result.size(); ++cell) {
    const auto close = in.close.values[cell], previous = in.previous.values[cell],
               volume = in.volume.values[cell], amount = in.turnover.values[cell],
               member = in.member.values[cell];
    if (positive(volume) && std::isfinite(close) && close >= 0 && positive(previous)) {
      // Deliberately preserve the v1 division followed by subtraction order.
      double value = close / previous;
      value -= 1;
      if (std::isfinite(value)) result[cell] = value;
    }
    if (std::isfinite(volume) && volume == 0 && std::isfinite(amount) && amount == 0 && positive(member))
      result[cell] = 0;
  }
  return result;
}

void adjust_values_into(std::span<double> output,
                        std::span<const double> values,
                        std::span<const double> historical_q,
                        std::span<const double> basis_q,
                        std::span<const std::int64_t> historical_segment,
                        std::span<const std::int64_t> basis_segment,
                        bool inverse) {
  const auto size = values.size();
  if (output.size() != size || historical_q.size() != size || basis_q.size() != size ||
      historical_segment.size() != size || basis_segment.size() != size)
    throw std::invalid_argument("Adjustment row symbol axes differ");
  for (std::size_t n = 0; n < size; ++n) {
    double result = missing;
    if (historical_segment[n] < 0 || historical_segment[n] != basis_segment[n] ||
        !positive(historical_q[n]) || !positive(basis_q[n])) {
      output[n] = result;
      continue;
    }
    const double scale = basis_q[n] / historical_q[n];
    const double value = inverse ? values[n] / scale : values[n] * scale;
    if (std::isfinite(value)) result = value;
    output[n] = result;
  }
}
std::vector<double> adjust_values(std::span<const double> values,
                                 std::span<const double> historical_q,
                                 std::span<const double> basis_q,
                                 std::span<const std::int64_t> historical_segment,
                                 std::span<const std::int64_t> basis_segment,
                                 bool inverse) {
  std::vector<double> result(values.size());
  adjust_values_into(result, values, historical_q, basis_q, historical_segment, basis_segment, inverse);
  return result;
}

AdjustmentResult derive_adjustment(std::span<const std::int64_t> dates,
                                   const Inputs& in, const AdjustmentState* previous_state) {
  validate(in, true);
  if (dates.size() != in.close.rows)
    throw std::invalid_argument("Adjustment dates differ from the matrix time axis");
  AdjustmentResult out;
  out.rows = in.close.rows; out.columns = in.close.columns;
  const auto cells = out.rows * out.columns;
  out.factor.assign(cells, missing); out.q.assign(cells, missing);
  out.segment.assign(cells, -1); out.known.assign(cells, 0);
  out.state = initial_state(out.columns, previous_state);
  auto& state = out.state;
  const std::size_t cols = out.columns;
  const std::size_t row_bytes = cols * sizeof(double);
  std::size_t last_computed_row = std::numeric_limits<std::size_t>::max();
  auto row_matches_prev = [&](std::size_t row) -> bool {
    const std::array<const MatrixView*, 6> fields = {
        &in.close, &in.previous, &in.volume, &in.turnover, &in.member, &in.suspended};
    if (last_computed_row != std::numeric_limits<std::size_t>::max()) {
      for (const auto* f : fields) {
        if (row_bytes && std::memcmp(f->values.data() + row * cols,
                                     f->values.data() + last_computed_row * cols, row_bytes))
          return false;
      }
      return true;
    }
    if (state.last_input.size() != cols * 6) return false;
    for (std::size_t k = 0; k < 6; ++k) {
      if (row_bytes && std::memcmp(fields[k]->values.data() + row * cols,
                                   state.last_input.data() + k * cols, row_bytes))
        return false;
    }
    return true;
  };

  for (std::size_t row = 0; row < out.rows; ++row) {
    const auto offset = row * cols;
    if (state.last_date && dates[row] < *state.last_date)
      throw std::invalid_argument("Adjustment dates must be chronological");
    if (state.last_date && dates[row] == *state.last_date) {
      if (!row_matches_prev(row))
        throw std::invalid_argument("Same-date market revision requires a new derived version and replay");
      if (last_computed_row != std::numeric_limits<std::size_t>::max()) {
        const auto prev_off = last_computed_row * cols;
        std::copy(out.factor.begin() + prev_off, out.factor.begin() + prev_off + cols, out.factor.begin() + offset);
        std::copy(out.q.begin() + prev_off, out.q.begin() + prev_off + cols, out.q.begin() + offset);
        std::copy(out.segment.begin() + prev_off, out.segment.begin() + prev_off + cols, out.segment.begin() + offset);
        std::copy(out.known.begin() + prev_off, out.known.begin() + prev_off + cols, out.known.begin() + offset);
      } else {
        std::copy(state.last_factor.begin(), state.last_factor.end(), out.factor.begin() + offset);
        std::copy(state.last_q.begin(), state.last_q.end(), out.q.begin() + offset);
        std::copy(state.last_segment.begin(), state.last_segment.end(), out.segment.begin() + offset);
        std::copy(state.last_known.begin(), state.last_known.end(), out.known.begin() + offset);
      }
      continue;
    }
    const double* __restrict__ p_close = in.close.values.data() + offset;
    const double* __restrict__ p_prev = in.previous.values.data() + offset;
    const double* __restrict__ p_vol = in.volume.values.data() + offset;
    const double* __restrict__ p_amt = in.turnover.values.data() + offset;
    const double* __restrict__ p_mem = in.member.values.data() + offset;
    const double* __restrict__ p_susp = in.suspended.values.data() + offset;
    double* __restrict__ o_fac = out.factor.data() + offset;
    double* __restrict__ o_q = out.q.data() + offset;
    std::int64_t* __restrict__ o_seg = out.segment.data() + offset;
    std::uint8_t* __restrict__ o_known = out.known.data() + offset;
    double* __restrict__ s_close = state.last_actual_close.data();
    double* __restrict__ s_cum = state.cumulative.data();
    std::int64_t* __restrict__ s_seg = state.segment.data();

    for (std::size_t n = 0; n < cols; ++n) {
      const double close = p_close[n], previous = p_prev[n],
                   volume = p_vol[n], amount = p_amt[n],
                   member = p_mem[n], suspended = p_susp[n];
      const bool no_trade = std::isfinite(volume) && volume == 0 && positive(member) &&
          ((std::isfinite(amount) && amount == 0) || (positive(suspended) && std::isnan(amount)));
      if (no_trade) {
        continue;
      }
      const bool amount_consistent = std::isnan(amount) || positive(amount);
      if (!positive(volume) || !std::isfinite(close) || close < 0 || !amount_consistent) {
        s_close[n] = s_cum[n] = missing;
        continue;
      }
      const bool anchor = positive(s_close[n]) && positive(s_cum[n]);
      const double factor = anchor && positive(previous) ? previous / s_close[n] : missing;
      const double cumulative = positive(factor) ? s_cum[n] * factor : missing;
      if (positive(factor) && positive(cumulative)) {
        o_fac[n] = factor; o_q[n] = cumulative;
        o_seg[n] = s_seg[n]; o_known[n] = 1;
        s_cum[n] = cumulative;
      } else {
        if (s_seg[n] == std::numeric_limits<std::int64_t>::max())
          throw std::invalid_argument("Adjustment segment counter overflow");
        ++s_seg[n];
        s_cum[n] = 1;
        o_q[n] = 1; o_seg[n] = s_seg[n];
      }
      s_close[n] = close;
    }
    state.last_date = dates[row];
    last_computed_row = row;
  }
  if (last_computed_row != std::numeric_limits<std::size_t>::max()) {
    const auto offset = last_computed_row * cols;
    state.last_input = input_row(in, last_computed_row);
    state.last_factor.assign(out.factor.begin() + offset, out.factor.begin() + offset + cols);
    state.last_q.assign(out.q.begin() + offset, out.q.begin() + offset + cols);
    state.last_segment.assign(out.segment.begin() + offset, out.segment.begin() + offset + cols);
    state.last_known.assign(out.known.begin() + offset, out.known.begin() + offset + cols);
  }
  return out;
}
} // namespace factorpool::market
