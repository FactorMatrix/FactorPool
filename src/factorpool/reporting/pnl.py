"""Amount labels and optional trace formatting around the existing matrix PnL."""
import math
from collections import defaultdict
try:
    from factorpool import _factorpool_native as native
except ImportError:
    import _factorpool_native as native
from ..reporting_options import monetary_options
from ..result_matrix import REASONS


def _number(value):
    return float(value) if value is not None and math.isfinite(value) else None


def format_trace(traces, info, dates, price_dates, analysis):
    book, unit = monetary_options(analysis)
    output = []
    for trace in traces:
        signal, valuation = trace["signal_index"], trace["valuation_index"]
        detail = info.get("transforms", {}).get(signal)
        for row in trace["rows"]:
            n = row["symbol_index"]
            row["symbol"] = info["symbols"][n]
            if "factor_arrays" in info:
                source = info['factor_arrays']
                row.update(raw_factor_status=REASONS[int(source['reason'][signal, n])],
                           raw_factor_ready=bool(source['ready'][signal, n]),
                           raw_factor_valid=bool(source['valid'][signal, n]))
            if detail is not None:
                row["decayed_alpha"] = _number(detail["decayed"][n])
                row["neutralized"] = _number(detail["neutralized"][n])
            else:
                row["decayed_alpha"] = row["raw_alpha"]
            value = row["pnl_fraction"]
            row["pnl"] = None if value is None else _number(value*book)
        trace.update(signal_date=dates[signal], valuation_date=price_dates[valuation],
                     signal_time=dates[signal]+"T15:00:00+08:00", book_size=book, pnl_unit=unit,
                     daily_pnl=None if trace.get("pnl_fraction") is None else _number(trace["pnl_fraction"]*book))
        output.append(trace)
    return output


def yearly_statistics(alpha, dates, annual_days):
    """Compute calendar-year metrics using the existing fixed-book conventions."""
    keys = ("turnover_series", "book_pnl_series")
    if any(key not in alpha or len(alpha[key]) != len(dates) for key in keys):
        return []
    years = defaultdict(list)
    for index, day in enumerate(dates):
        years[day[:4]].append(index)

    def average_positions(key, indices):
        values = alpha.get(key)
        if values is None or len(values) != len(dates):
            return None
        values = [_number(values[i]) for i in indices]
        return sum(values) / len(values) if values and all(v is not None for v in values) else None

    rows = []
    for year, indices in sorted(years.items()):
        stats = native.brain_summary([alpha["book_pnl_series"][i] for i in indices],
                                     [alpha["turnover_series"][i] for i in indices], annual_days)
        rows.append(dict(year=year, start=dates[indices[0]], end=dates[indices[-1]],
                         days=len(indices), **stats,
                         long_count=average_positions("long_positions", indices),
                         short_count=average_positions("short_positions", indices)))
    return rows


def add_amounts(diagnostics, analysis):
    book, unit = monetary_options(analysis)
    def amounts(alpha, dates=None):
        if "book_pnl_series" not in alpha:
            return
        scale = lambda values: [None if value is None else _number(value*book) for value in values]
        alpha["pnl"] = dict(book_size=book, unit=unit, cumulative=scale(alpha["constant_book_pnl"]))
        if dates is not None:
            alpha["yearly_stats"] = yearly_statistics(alpha, dates, analysis.get("annual_days", 252))
    for horizon in diagnostics["horizons"].values():
        horizon["pnl_book"] = dict(size=book, unit=unit)
        amounts(horizon["portfolios"]["alpha"], horizon.get("portfolio_dates"))
        for section in horizon.get("partitions", {}).values():
            amounts(section["alpha"], section.get("dates"))
    for horizon in diagnostics["horizons"].values():
        for portfolio in [horizon["portfolios"]["alpha"],
                          *(part["alpha"] for part in horizon.get("partitions", {}).values())]:
            for key in ("book_pnl_series", "constant_book_pnl", "long_positions", "short_positions"):
                portfolio.pop(key, None)
    diagnostics["conventions"].update(book_size=book, pnl_unit=unit,
        book_policy="fixed nominal reference book; holding exposures drift with prices; PnL accumulates arithmetically; book_size scales amounts only, without currency conversion or a trading account",
        pnl_fields="alpha.pnl.cumulative is the accumulated nominal amount; optional trace rows show daily contributions",
        yearly_stats="calendar-year fixed-book performance using the same local formulas as aggregate; long/short counts are daily averages of nonzero target positions")
