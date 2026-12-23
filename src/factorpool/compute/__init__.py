"""FactorPool basic compute package (financial bases, lags, growth rates, safe arithmetic)."""

from .engine import ComputeEngine, ComputeResult
from .expression import evaluate_expression, parse_and_validate_expression
from .financial import (
    build_pit_period_map,
    compute_mrq_at_quarter,
    compute_series_lag,
    compute_ttm_at_quarter,
    compute_ytd_at_quarter,
    evaluate_financial_basis_value,
    fiscal_quarter_of,
    shift_fiscal_quarter,
)
from .growth import compute_growth_scalar, compute_growth_series, growth_comparison_offset_delta
from .spec import (
    AvailabilityRule,
    ComputeFieldSpec,
    ComputeRequest,
    ExpressionSpec,
    FinancialBasis,
    GrowthType,
    validate_alias,
    validate_offset,
)

__all__ = [
    "AvailabilityRule",
    "ComputeEngine",
    "ComputeFieldSpec",
    "ComputeRequest",
    "ComputeResult",
    "ExpressionSpec",
    "FinancialBasis",
    "GrowthType",
    "build_pit_period_map",
    "compute_growth_scalar",
    "compute_growth_series",
    "compute_mrq_at_quarter",
    "compute_series_lag",
    "compute_ttm_at_quarter",
    "compute_ytd_at_quarter",
    "evaluate_expression",
    "evaluate_financial_basis_value",
    "fiscal_quarter_of",
    "growth_comparison_offset_delta",
    "parse_and_validate_expression",
    "shift_fiscal_quarter",
    "validate_alias",
    "validate_offset",
]
