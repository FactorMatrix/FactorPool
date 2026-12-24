"""Boundary-condition & streaming Parquet verification tests for FactorComputeEngine."""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import tempfile
import tracemalloc
import unittest

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from factorpool import PythonIndicator
from factorpool.consolidators import CalendarConsolidator, TimePeriodConsolidator
from factorpool.data.adapter import DatasetMetadata
from factorpool.data.calendar import MarketSessionProfile, get_market_session_profile
from factorpool.data.factor_bridge import FactorPanel, FieldBinding, _merge_secondary_dataset
from factorpool.factor_engine import (
    FactorComputeEngine,
    compute_factor_on_panel,
    compute_factor_streaming,
    compute_warmup_bars,
)


def _make_daily_panel(
    dates: list[str],
    symbols: list[str],
    close_mat: np.ndarray,
    *,
    signal_start_idx: int = 0,
    vol_mat: np.ndarray | None = None,
) -> FactorPanel:
    n_t, n_s = close_mat.shape
    ts = np.array([np.datetime64(f"{d}T15:00:00", "ns") for d in dates])
    sig = np.zeros(n_t, dtype=bool)
    sig[signal_start_idx:] = True
    fields = {"close": np.ascontiguousarray(close_mat, dtype=np.float64)}
    if vol_mat is not None:
        fields["volume"] = np.ascontiguousarray(vol_mat, dtype=np.float64)
    return FactorPanel(
        timestamps=ts,
        dates=list(dates),
        symbols=tuple(symbols),
        fields=fields,
        valid_mask=np.isfinite(close_mat),
        signal_mask=sig,
        frequency="1d",
        start_date=dates[signal_start_idx] if dates else "",
        end_date=dates[-1] if dates else "",
        snapshot_id="edge-test",
        datasets_used=["synthetic"],
        source_type="synthetic",
    )


class RollingMomentum(PythonIndicator):
    def __init__(self, period: int = 4):
        super().__init__()
        self.period = int(period)
        self.warm_up_period = self.period

    def update(self, input):
        m = self.ts.mean(input.close, self.period)
        d = self.ts.delta(input.close, 2)
        self.value = self.cs.zscore(self.add(m, d))
        return self.is_ready


class FactorEngineEdgeCasesTests(unittest.TestCase):
    def test_streaming_chunked_parquet_output_bit_exact_and_bounded_memory(self):
        rng = np.random.default_rng(123)
        n_t, n_s = 60, 25
        base = datetime(2024, 1, 2)
        dates = []
        d = base
        while len(dates) < n_t:
            if d.weekday() < 5:
                dates.append(d.strftime("%Y-%m-%d"))
            d += timedelta(days=1)
        symbols = [f"S{i:03d}" for i in range(n_s)]
        close = 10.0 + np.cumsum(rng.normal(0.0, 0.2, size=(n_t, n_s)), axis=0)
        full_panel = _make_daily_panel(dates, symbols, close, signal_start_idx=10)

        # Single-pass reference
        ref = compute_factor_on_panel(RollingMomentum(5), full_panel)
        ref_df = ref.to_long_dataframe(signal_window_only=True)

        # Streaming chunked execution with collect_in_memory=False -> Parquet
        def chunk_gen():
            for start in range(0, n_t, 12):
                end = min(n_t, start + 12)
                sub_sig = full_panel.signal_mask[start:end]
                yield FactorPanel(
                    timestamps=full_panel.timestamps[start:end],
                    dates=full_panel.dates[start:end],
                    symbols=full_panel.symbols,
                    fields={"close": full_panel.fields["close"][start:end]},
                    valid_mask=full_panel.valid_mask[start:end],
                    signal_mask=sub_sig,
                    frequency="1d",
                    start_date=dates[10],
                    end_date=dates[-1],
                    snapshot_id="edge-test",
                    datasets_used=["synthetic"],
                    source_type="synthetic",
                )

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "streamed_factor.parquet"
            tracemalloc.start()
            streamed = compute_factor_streaming(
                RollingMomentum(5),
                chunk_gen(),
                start_date=dates[10],
                end_date=dates[-1],
                keep_warmup_rows=False,
                output_parquet_path=out_path,
                collect_in_memory=False,
            )
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            self.assertEqual(streamed.values.shape, (0, n_s))
            self.assertEqual(streamed.chunk_count, 5)
            self.assertEqual(streamed.publication_count, ref.publication_count)
            self.assertEqual(streamed.output_parquet_path, str(out_path))
            self.assertEqual(streamed.written_rows, len(ref_df))
            self.assertTrue(out_path.exists())
            self.assertFalse(out_path.with_suffix(".parquet.tmp").exists())
            self.assertLess(peak_bytes, 50 * 1024 * 1024)  # bounded well under 50 MB

            pq_df = pq.read_table(out_path).to_pandas()
            self.assertEqual(len(pq_df), len(ref_df))
            self.assertListEqual(list(pq_df["symbol"]), list(ref_df["symbol"]))
            self.assertTrue(np.array_equal(pq_df["timestamp"].to_numpy(), ref_df["timestamp"].to_numpy()))
            self.assertTrue(np.array_equal(pq_df["is_valid"].to_numpy(), ref_df["is_valid"].to_numpy()))
            np.testing.assert_allclose(pq_df["value"].to_numpy(), ref_df["value"].to_numpy(), rtol=0.0, atol=1e-12, equal_nan=True)

            # Empty chunk stream also writes a valid empty Parquet with schema
            empty_path = Path(tmp) / "empty.parquet"
            empty_res = compute_factor_streaming(
                RollingMomentum(5),
                iter([]),
                output_parquet_path=empty_path,
                collect_in_memory=False,
            )
            self.assertEqual(empty_res.written_rows, 0)
            self.assertTrue(empty_path.exists())
            self.assertEqual(pq.read_table(empty_path).num_rows, 0)

    def test_dynamic_symbols_ipo_delisting_and_reordering_across_chunks(self):
        # 12 days across 3 chunks:
        # Chunk 1 (t=0..3): [A, B, C]
        # Chunk 2 (t=4..7): [C, A, D, B]  (IPO D added, order shuffled)
        # Chunk 3 (t=8..11): [D, C, A]    (B delisted, order shuffled)
        dates = [f"2024-01-{day:02d}" for day in range(2, 14)]
        # Deterministic series per symbol
        series = {
            "A": np.arange(10.0, 22.0, dtype=np.float64),
            "B": np.arange(20.0, 32.0, dtype=np.float64),
            "C": np.arange(30.0, 42.0, dtype=np.float64),
            "D": np.arange(100.0, 112.0, dtype=np.float64),
        }

        class MeanOnly(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.warm_up_period = 3

            def update(self, input):
                self.value = self.ts.mean(input.close, 3)
                return self.is_ready

        def make_chunk(t_slice: slice, syms: list[str]) -> FactorPanel:
            mat = np.column_stack([series[s][t_slice] for s in syms])
            return _make_daily_panel(dates[t_slice], syms, mat, signal_start_idx=0)

        chunks = [
            make_chunk(slice(0, 4), ["A", "B", "C"]),
            make_chunk(slice(4, 8), ["C", "A", "D", "B"]),
            make_chunk(slice(8, 12), ["D", "C", "A"]),
        ]
        res = compute_factor_streaming(MeanOnly(), chunks, keep_warmup_rows=True)
        self.assertEqual(res.symbols, ("A", "B", "C", "D"))
        self.assertEqual(res.values.shape, (12, 4))

        # Verify A (present all 12 days): at t=11, mean of [19, 20, 21] == 20.0
        col_a = res.symbols.index("A")
        col_b = res.symbols.index("B")
        col_c = res.symbols.index("C")
        col_d = res.symbols.index("D")
        self.assertAlmostEqual(res.values[11, col_a], 20.0, places=12)
        self.assertAlmostEqual(res.values[11, col_c], 40.0, places=12)
        # B delisted in chunk 3 (t=8..11) -> NaN in chunk 3, valid at t=7 -> mean(25,26,27)=26.0
        self.assertAlmostEqual(res.values[7, col_b], 26.0, places=12)
        self.assertTrue(np.all(np.isnan(res.values[8:, col_b])))
        # D IPO'd at t=4 (values 104, 105, 106, ...):
        # At t=0..3 NaN; at t=6 mean(104,105,106)=105.0; at t=11 mean(109,110,111)=110.0
        self.assertTrue(np.all(np.isnan(res.values[:4, col_d])))
        self.assertAlmostEqual(res.values[6, col_d], 105.0, places=12)
        self.assertAlmostEqual(res.values[11, col_d], 110.0, places=12)

    def test_pit_strict_disclosure_revisions_and_availability_time(self):
        meta = DatasetMetadata(
            dataset_id="test/pit_fin",
            market="CN",
            asset="stock",
            category="fundamental",
            frequency="quarterly",
            title="Test PIT Fin",
            schema_version="1.0",
            fields=(),
            instrument_column="symbol",
            time_column="report_date",
            date_column="publish_date",
            disclosed_column="publish_date",
            report_period_column="report_date",
            is_financial=True,
            is_event=False,
            is_intraday=False,
            has_instrument=True,
            has_time_axis=True,
            period_kind="quarterly",
            start_date="2023-01-01",
            end_date="2024-12-31",
            total_periods=4,
            available_periods=4,
            empty_periods=0,
            missing_periods=0,
        )
        sec_df = pd.DataFrame({
            "symbol": ["000001.SZ", "000001.SZ"],
            "report_date": pd.to_datetime(["2023-12-31", "2023-12-31"]),
            "publish_date": pd.to_datetime(["2024-04-10", "2024-04-20"]),
            "roe": [0.12, 0.15],
        })
        ts_list = pd.to_datetime([
            "2024-04-09 15:00:00",
            "2024-04-10 10:00:00",
            "2024-04-10 15:00:00",
            "2024-04-21 15:00:00",
        ])
        base_df = pd.DataFrame({
            "_ts": ts_list,
            "_date_str": [t.strftime("%Y-%m-%d") for t in ts_list],
            "_inst_str": ["000001.SZ"] * 4,
        })
        binding = [FieldBinding(alias="roe", dataset_id="test/pit_fin", field_name="roe")]

        # Default availability_time="15:00:00" -> Apr 10 10:00 MUST NOT see Apr 10 disclosure
        out_close = _merge_secondary_dataset(
            base_df, sec_df, meta, binding, primary_freq="1m", availability_time="15:00:00"
        )
        roe_c = out_close["roe"].to_numpy(dtype=np.float64)
        self.assertTrue(np.isnan(roe_c[0]))
        self.assertTrue(np.isnan(roe_c[1]))
        self.assertAlmostEqual(roe_c[2], 0.12, places=12)
        self.assertAlmostEqual(roe_c[3], 0.15, places=12)

        # Configurable availability_time="09:00:00" -> Apr 10 10:00 CAN see 0.12
        out_open = _merge_secondary_dataset(
            base_df, sec_df, meta, binding, primary_freq="1m", availability_time="09:00:00"
        )
        roe_o = out_open["roe"].to_numpy(dtype=np.float64)
        self.assertTrue(np.isnan(roe_o[0]))
        self.assertAlmostEqual(roe_o[1], 0.12, places=12)
        self.assertAlmostEqual(roe_o[2], 0.12, places=12)
        self.assertAlmostEqual(roe_o[3], 0.15, places=12)

    def test_market_session_profiles_and_warmup_ratios(self):
        cn = get_market_session_profile("cn_stock")
        us = get_market_session_profile("us_stock")
        hk = get_market_session_profile("hk_stock")
        crypto = get_market_session_profile("crypto")
        fut = get_market_session_profile("cn_futures")

        self.assertEqual(cn.bars_per_day_1m, 240)
        self.assertEqual(us.bars_per_day_1m, 390)
        self.assertEqual(hk.bars_per_day_1m, 330)
        self.assertEqual(crypto.bars_per_day_1m, 1440)
        self.assertTrue(any(s.crosses_midnight for s in fut.sessions))

        class MultiConsFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.warm_up_period = 10
                self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=5)), self.on_5m)
                self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=15)), self.on_15m)

            def on_5m(self, bar):
                pass

            def on_15m(self, bar):
                pass

        ind = MultiConsFactor()
        # 5m base + (5m, 15m) consolidators -> max ratio = 15/5 = 3 -> 10 * 3 = 30
        self.assertEqual(compute_warmup_bars(ind, base_frequency="5m", session_profile="cn_stock"), 30)
        # 1m base + (5m, 15m) consolidators -> max ratio = 15/1 = 15 -> 10 * 15 = 150
        self.assertEqual(compute_warmup_bars(ind, base_frequency="1m", session_profile="cn_stock"), 150)

    def test_consolidator_empty_middle_chunk_and_incomplete_tail(self):
        # Verify an empty chunk in the middle of streaming does not break carryover
        # and an incomplete tail bucket is not leaked prematurely.
        t0 = datetime(2024, 1, 2, 9, 31)
        bars_ts = [t0 + timedelta(minutes=i) for i in range(8)]  # 09:31..09:38 (1 complete 5m bar + 3m tail)

        class Cons5mFactor(PythonIndicator):
            def __init__(self):
                super().__init__()
                self.warm_up_period = 1
                self.emitted_times = []
                self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=5)), self.on_5m)

            def on_5m(self, bar):
                self.emitted_times.append(bar.end_time)
                self.value = bar.close
                return True

        def make_min_chunk(indices: list[int]) -> FactorPanel:
            ts = np.array([np.datetime64(bars_ts[i], "ns") for i in indices], dtype="datetime64[ns]")
            dates = [bars_ts[i].strftime("%Y-%m-%d") for i in indices]
            n_t = len(indices)
            vals = np.array([[10.0 + i, 20.0 + i] for i in indices], dtype=np.float64).reshape(n_t, 2)
            return FactorPanel(
                timestamps=ts,
                dates=dates,
                symbols=("A", "B"),
                fields={"open": vals, "high": vals, "low": vals, "close": vals, "volume": np.ones((n_t, 2))},
                valid_mask=np.ones((n_t, 2), dtype=bool),
                signal_mask=np.ones(n_t, dtype=bool),
                frequency="1m",
                start_date="2024-01-02",
                end_date="2024-01-02",
                snapshot_id="cons-edge",
                datasets_used=["synthetic"],
                source_type="synthetic",
            )

        ind = Cons5mFactor()
        chunks = [make_min_chunk([0, 1, 2]), make_min_chunk([]), make_min_chunk([3, 4, 5, 6, 7])]
        res = compute_factor_streaming(ind, chunks, keep_warmup_rows=True)
        # Only the completed 09:31-09:35 5-min bar should be emitted; the 3-minute tail (09:36-09:38) must NOT leak
        self.assertEqual(res.publication_count, 1)
        self.assertEqual(len(ind.emitted_times), 1)


if __name__ == "__main__":
    unittest.main()
