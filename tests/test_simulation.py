"""Independent matrix targets, decay semantics, settings integration, and partition acceptance."""
from copy import deepcopy
from datetime import date, timedelta
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from factorpool import PythonIndicator, _factorpool_native as native
from factorpool.factor_engine import FrameInput
from factorpool.runner import run
from factorpool.settings import normalize_settings
from factorpool.simulation import alpha_targets
from native_publication import publication_bits
from script_fixtures import result_values


DATA = dict(provider='fixture', universe='fixture')


def decay_reference(factors, members, period):
    """Per-day C++20 native ts.decay_linear reference with symbol-axis resets."""
    class LinearDecay(PythonIndicator):
        def __init__(self, p):
            super().__init__()
            self.period = p

        def update(self, input):
            self.value = self.ts.decay_linear(input.value, self.period)
            return self.is_ready

    ind = LinearDecay(period)
    out = np.full(factors.shape, np.nan, dtype=np.float64)
    epoch = date(2024, 1, 2)
    symbols = [f'S{n:04d}' for n in range(factors.shape[1])]
    for t, row in enumerate(factors):
        col_idx = np.flatnonzero(members[t] > 0)
        axis = [symbols[n] for n in col_idx]
        ind._set_symbols(axis)
        if col_idx.size == 0:
            continue
        ind._begin_step('default')
        vec = np.where(np.isfinite(row[col_idx]), row[col_idx], np.nan).astype(np.float64)
        dt = epoch + timedelta(days=t)
        ind.update(FrameInput(time=dt, end_time=dt, symbols=axis, _fields={'value': vec}))
        out[t, col_idx] = np.asarray(ind.value, dtype=np.float64)
    return out


def reference_targets(values, members, neutralization='MARKET', cap=0):
    out = np.zeros(values.shape)
    for t, row in enumerate(values):
        selected = np.isfinite(row) & np.isfinite(members[t]) & (members[t] > 0)
        data = row[selected].copy()
        if neutralization == 'MARKET' and len(data):
            data -= np.mean(data)
        norm = np.sum(abs(data))
        if not norm > 0:
            out[t] = 0 if data.size and np.isfinite(norm) and norm == 0 else np.nan
        else:
            out[t, selected] = data / norm
            if cap:
                out[t] = np.clip(out[t], -cap, cap)
    return out


class AlphaTargetTests(unittest.TestCase):
    def test_holding_selection_precedes_neutralization_normalization_and_cap(self):
        factors = np.array([[1., 2, 100], [3, 5, 8], [np.nan] * 3])
        members = np.ones_like(factors)
        selection = np.array([[1, 1, 0], [0, 0, 0], [0, 0, 0]], dtype=bool)
        settings = normalize_settings(dict(truncation=.4), DATA)
        details = {}
        actual = alpha_targets(
            factors, members, settings,
            selection_membership=selection,
            details=details, trace_indices=[0, 1, 2],
        )
        np.testing.assert_allclose(actual[0], [-.4, .4, 0], rtol=0, atol=1e-15)
        np.testing.assert_array_equal(actual[1], [0, 0, 0])
        self.assertTrue(np.isnan(actual[2]).all())
        np.testing.assert_allclose(details['trace'][0]['neutralized'], [-.5, .5, np.nan], equal_nan=True)
        self.assertEqual(details['constraints'][0]['valid_count'], 2)
        self.assertAlmostEqual(details['constraints'][0]['target_gross'], .8)
        self.assertEqual(details['constraints'][1]['target_gross'], 0)
        self.assertEqual(details['constraints'][2]['status'], 'no_valid_weights')

    def test_holding_selection_does_not_reset_decay_and_can_reuse_its_original_history(self):
        factors = np.array([[1., 3, 2], [2, 2, 3], [3, 1, 4], [6, 2, 5]])
        members = np.ones_like(factors)
        selection = np.ones_like(factors, dtype=bool)
        selection[2:, 0] = False
        settings = normalize_settings(dict(decay=3, truncation=.3), DATA)
        oracle = decay_reference(factors, members, 3)
        expected = reference_targets(oracle, selection, cap=.3)
        details = {}
        actual = alpha_targets(
            factors, members, settings, details=details,
            trace_indices=[2, 3], selection_membership=selection,
        )
        np.testing.assert_allclose(actual, expected, atol=2e-14, equal_nan=True)
        self.assertAlmostEqual(details['trace'][2]['decayed'][0], 14 / 6)
        self.assertEqual(actual[2, 0], 0)
        with patch('factorpool.simulation._decayed', side_effect=AssertionError('decay was recomputed')):
            reused = alpha_targets(
                factors, members, settings,
                selection_membership=selection, transformed=oracle,
            )
        np.testing.assert_allclose(reused, actual, atol=2e-14, equal_nan=True)
        self.assertTrue(np.isnan(actual[:2]).all())

    def test_holding_selection_and_reused_transform_must_share_the_factor_axes(self):
        factors = np.array([[1., 2, 3], [4, 5, 6]])
        members = np.ones_like(factors)
        settings = normalize_settings(dict(truncation=.2), DATA)
        with self.assertRaisesRegex(ValueError, 'selection membership'):
            alpha_targets(factors, members, settings, selection_membership=np.ones((1, 3)))
        with self.assertRaisesRegex(ValueError, 'Transformed Alpha'):
            alpha_targets(factors, members, settings, transformed=np.ones((2, 2)))

    def test_default_controls_preserve_the_original_native_report(self):
        factors = np.array([[1., 2, 3], [2, 3, 1], [1, 3, 2]])
        returns = np.array([[0., 0, 0], [.1, 0, -.1], [-.1, .2, 0], [.02, -.01, 0]])
        members = np.ones_like(factors)
        weights = alpha_targets(factors, members, normalize_settings({}, DATA))
        self.assertIsNone(weights)
        before = native.prepare_research(factors, returns, members)
        after = native.prepare_research(factors, returns, members, weights)
        self.assertEqual(publication_bits(native.analyze(before, 3, 3, 1)),
                         publication_bits(native.analyze(after, 3, 3, 1)))
        self.assertEqual(publication_bits(native.portfolio_report(before, 3, 1, 252)),
                         publication_bits(native.portfolio_report(after, 3, 1, 252)))

    def test_none_market_and_truncation_change_actual_weights_without_relevering(self):
        factors = np.array([[1., 2, 3], [-3, 1, 2], [5, 5, 5], [0, 0, 0], [np.nan] * 3])
        members = np.ones_like(factors)
        before = factors.copy()
        for neutralization in ('NONE', 'MARKET'):
            for cap in (0, .2):
                if neutralization == 'MARKET' and cap == 0:
                    continue
                with self.subTest(neutralization=neutralization, cap=cap):
                    actual = alpha_targets(
                        factors, members,
                        normalize_settings(dict(neutralization=neutralization, truncation=cap), DATA),
                    )
                    expected = reference_targets(factors, members, neutralization, cap)
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-15, equal_nan=True)
                    self.assertEqual(actual.dtype, np.dtype('float64'))
                    self.assertTrue(actual.flags.c_contiguous)
                    if cap:
                        self.assertLessEqual(np.nanmax(abs(actual)), cap)
                        self.assertLess(np.sum(abs(actual[0])), 1)
        np.testing.assert_array_equal(factors, before)
        masked = np.array([[1., np.nan, 3, 100]])
        membership = np.array([[1., 1, 1, 0]])
        actual = alpha_targets(masked, membership, normalize_settings(dict(truncation=.4), DATA))
        np.testing.assert_allclose(actual, [[-.4, 0, .4, 0]], atol=1e-15)

    def test_decay_uses_shared_window_and_has_no_future_dependency(self):
        factors = np.array([[1., 3, 2], [2, 2, 3], [3, 1, 4], [6, 2, 5]])
        members = np.ones_like(factors)
        settings = normalize_settings(dict(decay=3), DATA)
        actual = alpha_targets(factors, members, settings)
        self.assertTrue(np.isnan(actual[:2]).all())
        np.testing.assert_allclose(actual[2], [-.0625, -.4375, .5], atol=2e-14)
        oracle = decay_reference(factors, members, 3)
        np.testing.assert_allclose(actual, reference_targets(oracle, members), atol=2e-14, equal_nan=True)
        prefix = alpha_targets(factors[:3], members[:3], settings)
        np.testing.assert_allclose(prefix, actual[:3], atol=2e-14, equal_nan=True)
        changed_future = factors.copy()
        changed_future[3] = [1000, -1000, 0]
        np.testing.assert_allclose(alpha_targets(changed_future, members, settings)[:3], prefix, atol=2e-14, equal_nan=True)

    def test_decay_missing_observations_and_membership_reset_match_shared_indicator(self):
        factors = np.array([
            [1., 2, 3], [2, 4, 6], [np.nan, 6, 9], [4, 8, 12],
            [5, 10, 15], [6, 12, 18], [7, 14, 21],
        ])
        members = np.ones_like(factors)
        members[4, 0] = 0
        settings = normalize_settings(dict(decay=2), DATA)
        actual = alpha_targets(factors, members, settings)
        decayed = decay_reference(factors, members, 2)
        expected = reference_targets(decayed, members)
        np.testing.assert_allclose(actual, expected, atol=2e-14, equal_nan=True)
        self.assertTrue(np.isnan(actual[0]).all())
        self.assertTrue(np.isfinite(actual[2, 0]))
        self.assertEqual(actual[4, 0], 0)
        self.assertTrue(np.isfinite(actual[5, 0]))


class SettingsIntegrationTests(unittest.TestCase):
    def test_script_settings_change_alpha_but_preserve_raw_values_and_ic(self):
        template = (
            'from factorpool import PythonIndicator\n'
            'config = CONFIG\n'
            'class CloseFactor(PythonIndicator):\n'
            '    def update(self, input):\n'
            '        self.value = input.close\n'
            '        return True\n'
            'if __name__ == "__main__":\n'
            '    CloseFactor.run(config)\n'
        )
        reports, exports = [], []
        for supplied in (
            {},
            dict(neutralization='NONE', truncation=.2),
            dict(neutralization='NONE', truncation=.2, decay=2),
        ):
            settings = dict(start_date='2024-01-02', end_date='2024-01-04', universe='fixture', **supplied)
            config = dict(settings=settings, data=dict(provider='fixture'), factor=dict())
            source = template.replace('CONFIG', repr(config))
            with tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                (directory / 'request.json').write_text(json.dumps(dict(name='settings integration', source_code=source)))
                run(directory)
                report = json.loads((directory / 'result.json').read_text())
                reports.append(report)
                exports.append(json.dumps(result_values(directory), sort_keys=True, allow_nan=False))
                self.assertEqual(
                    report['metadata']['effective_config']['settings']['neutralization'],
                    settings.get('neutralization', 'MARKET'),
                )
        self.assertEqual(exports[0], exports[1])
        self.assertEqual(exports[1], exports[2])
        self.assertEqual(reports[2]['metadata']['effective_config']['settings']['decay'], 2)
        self.assertNotEqual(reports[0]['summary']['returns'], reports[1]['summary']['returns'])
        self.assertEqual(reports[0]['summary']['ic_mean'], reports[1]['summary']['ic_mean'])
        self.assertEqual(reports[0]['summary']['rank_ic_mean'], reports[1]['summary']['rank_ic_mean'])


class NativeTargetTests(unittest.TestCase):
    def test_custom_alpha_weights_are_owned_and_leave_raw_ic_groups_unchanged(self):
        factors = np.array([[np.nan, 1., 2], [3, 2, 1]])
        returns = np.array([[0., 0, 0], [.1, 0, -.2], [.2, .1, 0]])
        members = np.ones_like(factors)
        weights = np.array([[.2, 0, -.1], [.1, .1, 0]])
        before = native.prepare_research(factors, returns, members)
        after = native.prepare_research(factors, returns, members, weights)
        self.assertEqual(publication_bits(native.analyze(before, 3, 3, 1)),
                         publication_bits(native.analyze(after, 3, 3, 1)))
        old = native.portfolio_report(before, 3, 1, 252)['strategies']
        new = native.portfolio_report(after, 3, 1, 252)['strategies']
        for name in old:
            if name != 'alpha':
                self.assertEqual(old[name], new[name])
        alpha = new['alpha']
        np.testing.assert_allclose(alpha['returns'], [.04, .03], atol=1e-14)
        np.testing.assert_allclose(alpha['turnover_series'], [.3, .3], atol=1e-14)
        np.testing.assert_allclose(alpha['long_positions'], [1, 2])
        np.testing.assert_allclose(alpha['short_positions'], [1, 0])
        self.assertNotIn('max_weight_series', alpha)
        self.assertNotIn('positions', alpha)
        self.assertNotEqual(alpha['returns'], old['alpha']['returns'])
        weights[:] = 100
        self.assertEqual(publication_bits(native.portfolio_report(after, 3, 1, 252)['strategies']),
                         publication_bits(new))
        stats = native.performance_stats(alpha['returns'], alpha['turnover_series'], alpha['book_pnl_series'], 252)
        for key, value in stats.items():
            self.assertEqual(value, alpha[key])

    def test_invalid_target_axes_partial_missing_gross_and_pool_violations_fail(self):
        factors, returns, members = [[1., 2, 3]], [[0.] * 3, [.1, 0, -.1]], [[1., 1, 0]]
        for weights in (
            [[.1, .2]],
            [[.1, .2, 0], [.1, .2, 0]],
            [[.1, np.nan, 0]],
            [[.1, np.inf, 0]],
            [[1., 1, 0]],
            [[.1, 0, .1]],
        ):
            with self.subTest(weights=weights):
                with self.assertRaises(ValueError):
                    native.prepare_research(factors, returns, members, weights)
        for weights, expected in (([[np.nan] * 3], None), ([[0.] * 3], 0)):
            prepared = native.prepare_research(factors, returns, members, weights)
            alpha = native.portfolio_report(prepared, 3, 1, 252)['strategies']['alpha']
            self.assertEqual(alpha['returns'][0], expected)
        with self.assertRaises(ValueError):
            native.performance_stats([.1], [1, 0], [.1], 252)


def partition_reference(returns, turnover, book):
    values = np.asarray(returns, dtype=float)
    book = np.asarray(book, dtype=float)
    nav = np.cumprod(1 + values)
    peaks = np.maximum.accumulate(np.r_[1., nav])[1:]
    volatility = np.std(values, ddof=1) * np.sqrt(252)
    arithmetic = np.cumsum(book)
    book_peak = np.maximum.accumulate(np.r_[0., arithmetic])[1:]
    book_sharpe = np.mean(book) / np.std(book, ddof=1) * np.sqrt(252)
    book_return = float(np.mean(book) * 504)
    return dict(
        n=len(values), missing=0, annual_return=float(np.mean(values) * 252),
        annual_volatility=float(volatility),
        sharpe=float(np.mean(values) / np.std(values, ddof=1) * np.sqrt(252)),
        cagr=float(np.prod(1 + values) ** (252 / len(values)) - 1),
        max_drawdown=float(np.min(nav / peaks - 1)),
        brain_style=dict(
            sharpe=float(book_sharpe),
            fitness=float(book_sharpe * np.sqrt(abs(book_return) / max(np.mean(turnover), .125))),
            returns=book_return,
            turnover=float(np.mean(turnover)),
            margin=float(np.sum(book) / np.sum(turnover)),
            drawdown=float(np.max(book_peak - arithmetic) * 2),
        ),
        nav=nav.tolist(),
        drawdown_series=(nav / peaks - 1).tolist(),
        constant_book_pnl=arithmetic.tolist(),
    )


def partition_fixture():
    dates = ['2024-02-27', '2024-02-28', '2024-02-29', '2024-03-01', '2024-03-04']
    returns, turnover = [.1, -.1, .2, -.2, .05], [1., .1, .2, .2, .1]
    alpha = partition_reference(returns, turnover, returns)
    alpha.update(
        returns=returns, turnover_series=turnover, book_pnl_series=returns.copy(),
        long_positions=[2] * 5, short_positions=[2] * 5,
    )
    opposite = [-value for value in returns]
    other = partition_reference(opposite, turnover, opposite)
    other.update(returns=opposite, turnover_series=turnover.copy(), book_pnl_series=opposite.copy())
    return dict(
        version=3,
        horizons={
            '1': dict(
                portfolio_dates=dates,
                portfolios=dict(alpha=alpha, long_G1=other),
                series=dict(ic=[.1, .2], rank_ic=[.2, .3]),
            )
        },
    )


class TestPeriodTests(unittest.TestCase):
    def test_calendar_boundaries_include_leap_months_weeks_and_explicit_zero(self):
        from factorpool.reporting.partition import test_start
        self.assertEqual(test_start('2024-03-31', 'P1M'), '2024-03-01')
        self.assertEqual(test_start('2023-03-31', 'P1M'), '2023-03-01')
        self.assertEqual(test_start('2024-02-29', 'P1Y'), '2023-03-01')
        self.assertEqual(test_start('2024-03-31', 'P2W'), '2024-03-18')
        self.assertIsNone(test_start('2024-03-31', 'P0Y0M'))
        self.assertIsNone(test_start('2024-03-31', 'P0D'))
        for period in ('P', 'PT1H', 'P-1M'):
            with self.subTest(period=period):
                with self.assertRaises(ValueError):
                    test_start('2024-03-31', period)

    def test_explicit_zero_reuses_full_statistics_and_leaves_curves_unchanged(self):
        from factorpool.reporting.partition import add_test_period
        diagnostics = partition_fixture()
        before = deepcopy(diagnostics)
        with patch.object(native, 'performance_stats', side_effect=AssertionError('Default period must reuse existing statistics')), \
                patch.object(native, 'brain_summary', side_effect=AssertionError('No default-period recomputation')):
            add_test_period(diagnostics, 'P0Y0M', '2024-03-01', 252)
        horizon = diagnostics['horizons']['1']
        self.assertIsNone(diagnostics['test_period']['start'])
        self.assertEqual(horizon['partitions'], {})
        self.assertEqual(horizon['portfolios'], before['horizons']['1']['portfolios'])
        self.assertEqual(horizon['series'], before['horizons']['1']['series'])

    def test_train_test_statistics_match_independent_daily_math_without_changing_full_report(self):
        from factorpool.reporting.partition import add_test_period
        diagnostics = partition_fixture()
        before = deepcopy(diagnostics)
        with patch.object(native, 'performance_stats', wraps=native.performance_stats) as performance, \
                patch.object(native, 'brain_summary', wraps=native.brain_summary) as summary:
            add_test_period(diagnostics, 'P2D', '2024-03-01', 252)
        self.assertEqual(performance.call_count, 1, 'Only TRAIN needs full alpha curves')
        self.assertEqual(summary.call_count, 1, 'TEST needs the six-metric reduction only')
        self.assertEqual(diagnostics['test_period']['start'], '2024-02-29')
        horizon = diagnostics['horizons']['1']
        for key, value in before['horizons']['1'].items():
            self.assertEqual(horizon[key], value)
        sections = horizon['partitions']
        self.assertEqual((sections['train']['start'], sections['train']['end'], sections['train']['count']),
                         ('2024-02-27', '2024-02-28', 2))
        self.assertEqual((sections['test']['start'], sections['test']['end'], sections['test']['count']),
                         ('2024-02-29', '2024-03-01', 2))
        self.assertEqual(sections['train']['outside_window_count'], 1)
        self.assertEqual(sections['test']['outside_window_count'], 1)
        alpha = horizon['portfolios']['alpha']
        for name, index in (('train', slice(0, 2)), ('test', slice(2, 4))):
            expected = partition_reference(alpha['returns'][index], alpha['turnover_series'][index], alpha['book_pnl_series'][index])
            actual = sections[name]['alpha']
            self.assertNotIn('portfolios', sections[name])
            for key in ('sharpe', 'fitness', 'returns', 'turnover', 'margin', 'drawdown'):
                self.assertAlmostEqual(actual['brain_style'][key], expected['brain_style'][key], places=10)
            self.assertEqual(sections[name]['dates'], horizon['portfolio_dates'][index])
            if name == 'test':
                self.assertEqual(set(actual), {'brain_style'})
                continue
            for key in ('annual_return', 'annual_volatility', 'sharpe', 'cagr', 'max_drawdown'):
                self.assertAlmostEqual(actual[key], expected[key], places=10)
            self.assertEqual(actual['n'], expected['n'])
            for key in ('nav', 'drawdown_series', 'constant_book_pnl'):
                np.testing.assert_allclose(actual[key], expected[key], atol=2e-14)
            for key in ('returns', 'turnover_series', 'book_pnl_series', 'long_positions', 'short_positions'):
                self.assertEqual(actual[key], alpha[key][index])
            for key in ('positions', 'max_weight_series', 'period_returns', 'constant_book_drawdown'):
                self.assertNotIn(key, actual)
        np.testing.assert_allclose([row['value'] for row in sections['train']['alpha']['monthly']], [-.01], atol=1e-14)
        self.assertAlmostEqual(sections['train']['alpha']['yearly'][0]['value'], -.01)
        empty = partition_fixture()
        add_test_period(empty, 'P10Y', '2024-03-01', 252)
        train = empty['horizons']['1']['partitions']['train']
        self.assertEqual(train['count'], 0)
        self.assertIsNone(train['start'])
        self.assertIsNone(train['end'])
        self.assertIsNone(train['alpha']['sharpe'])

    def test_validation_window_excludes_before_start_and_future_valuation_tail(self):
        from factorpool.reporting.partition import add_test_period
        diagnostics = partition_fixture()
        before = deepcopy(diagnostics)
        add_test_period(diagnostics, 'P1D', '2024-03-01', 252, factor_start='2024-02-28')
        window = diagnostics['test_period']
        self.assertEqual(window['start'], '2024-03-01')
        self.assertEqual(window['evaluation_start'], '2024-02-28')
        self.assertEqual(window['evaluation_end'], '2024-03-01')
        horizon = diagnostics['horizons']['1']
        self.assertEqual(horizon['portfolio_dates'], before['horizons']['1']['portfolio_dates'])
        self.assertEqual(horizon['portfolios'], before['horizons']['1']['portfolios'])
        self.assertEqual(horizon['series'], before['horizons']['1']['series'])
        train, test = horizon['partitions']['train'], horizon['partitions']['test']
        self.assertEqual(train['dates'], ['2024-02-28', '2024-02-29'])
        self.assertEqual(test['dates'], ['2024-03-01'])
        self.assertEqual((train['count'], test['count']), (2, 1))
        self.assertEqual((train['outside_window_count'], test['outside_window_count']), (2, 2))
        self.assertEqual(set(test['alpha']), {'brain_style'})
        self.assertAlmostEqual(test['alpha']['brain_style']['returns'], -.2 * 504)
        self.assertAlmostEqual(test['alpha']['brain_style']['drawdown'], .4)
        np.testing.assert_allclose(train['alpha']['nav'], np.cumprod([.9, 1.2]), atol=1e-14)
        self.assertNotIn('portfolios', test)
        self.assertNotIn('portfolios', train)
        self.assertEqual(len(horizon['portfolios']['alpha']['nav']), 5)
        self.assertEqual(horizon['portfolio_dates'][-1], '2024-03-04')


if __name__ == '__main__':
    unittest.main()
