"""Tests for universal data access: left-closed right-open date filtering across all Arrow types,
unified Parquet/FQDB filtering & projection with temporary filter columns, read_range == read_batches,
real FreeQuantDB Catalog v6 compatibility, and mixed-source factor computation.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from factorpool import PythonIndicator, compute_factor
from factorpool.data.catalog import DataCatalog
from factorpool.data.reader import DataReader

ROOT = Path(__file__).resolve().parent.parent
REAL_FQDB_CATALOG = ROOT.parent / "FreeQuantDB" / "catalog"


class LeftClosedRightOpenAndUnifiedIOTests(unittest.TestCase):
    def _assert_range_and_batches_equal(self, reader: DataReader, ds_id: str, **kwargs) -> pd.DataFrame:
        df_range, _ = reader.read(ds_id, **kwargs)
        batches = list(reader.read_batches(ds_id, batch_size=2, **kwargs))
        df_batch = pd.concat(batches, ignore_index=True) if batches else pd.DataFrame(columns=df_range.columns)
        self.assertListEqual(list(df_range.columns), list(df_batch.columns))
        self.assertEqual(len(df_range), len(df_batch))
        if not df_range.empty:
            pd.testing.assert_frame_equal(df_range.reset_index(drop=True), df_batch.reset_index(drop=True))
        return df_range

    def test_all_physical_arrow_date_and_timestamp_types_left_closed_right_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cat = DataCatalog(adapter_mode="parquet")
            reader = DataReader(cat)

            # 1. Arrow date32 & date64
            for dtype_name, pa_type in (("date32", pa.date32()), ("date64", pa.date64())):
                p = root / f"{dtype_name}.parquet"
                tbl = pa.table({
                    "instrument": pa.array(["A", "A", "A", "A"]),
                    "trading_date": pa.array([date(2024, 4, 9), date(2024, 4, 10), date(2024, 4, 11), date(2024, 4, 12)], type=pa_type),
                    "close": pa.array([1.0, 2.0, 3.0, 4.0]),
                })
                pq.write_table(tbl, p)
                ds_id = f"test/{dtype_name}"
                cat.register_parquet(ds_id, p, frequency="1d")
                df = self._assert_range_and_batches_equal(
                    reader, ds_id, fields=["close"], start_date="2024-04-10", end_date="2024-04-11"
                )
                self.assertListEqual(df["close"].tolist(), [2.0, 3.0])

            # 2. Timestamp s, ms, us, ns (naive) — including 23:59:59.999999999 on end_date!
            for unit, end_ts_str in (
                ("s", "2024-04-11 23:59:59"),
                ("ms", "2024-04-11 23:59:59.999"),
                ("us", "2024-04-11 23:59:59.999999"),
                ("ns", "2024-04-11 23:59:59.999999999"),
            ):
                p = root / f"ts_{unit}.parquet"
                ts_vals = pd.Series([
                    pd.Timestamp("2024-04-09 23:59:59"),
                    pd.Timestamp("2024-04-10 00:00:00"),
                    pd.Timestamp(end_ts_str),
                    pd.Timestamp("2024-04-12 00:00:00"),
                ]).astype(f"datetime64[{unit}]")
                tbl = pa.table({
                    "instrument": pa.array(["A", "A", "A", "A"]),
                    "datetime": pa.array(ts_vals, type=pa.timestamp(unit)),
                    "close": pa.array([10.0, 20.0, 30.0, 40.0]),
                })
                pq.write_table(tbl, p)
                ds_id = f"test/ts_{unit}"
                cat.register_parquet(ds_id, p, frequency="1m")
                df = self._assert_range_and_batches_equal(
                    reader, ds_id, fields=["close"], start_date="2024-04-10", end_date="2024-04-11"
                )
                self.assertListEqual(df["close"].tolist(), [20.0, 30.0], msg=f"Failed for timestamp[{unit}]")

            # 3. Timezone-aware Timestamp (Asia/Shanghai & UTC)
            for tz_name in ("Asia/Shanghai", "UTC"):
                p = root / f"ts_tz_{tz_name.replace('/', '_')}.parquet"
                ts_vals = pd.DatetimeIndex([
                    pd.Timestamp("2024-04-09 23:59:59", tz=tz_name),
                    pd.Timestamp("2024-04-10 00:00:00", tz=tz_name),
                    pd.Timestamp("2024-04-11 23:59:59.999999", tz=tz_name),
                    pd.Timestamp("2024-04-12 00:00:00", tz=tz_name),
                ])
                tbl = pa.table({
                    "instrument": pa.array(["A", "A", "A", "A"]),
                    "datetime": pa.array(ts_vals, type=pa.timestamp("us", tz=tz_name)),
                    "close": pa.array([1.0, 2.0, 3.0, 4.0]),
                })
                pq.write_table(tbl, p)
                ds_id = f"test/tz_{tz_name.replace('/', '_')}"
                cat.register_parquet(ds_id, p, frequency="1m")
                df = self._assert_range_and_batches_equal(
                    reader, ds_id, fields=["close"], start_date="2024-04-10", end_date="2024-04-11"
                )
                self.assertListEqual(df["close"].tolist(), [2.0, 3.0], msg=f"Failed for tz={tz_name}")

            # 4. ISO date strings & ISO datetime strings (including nanosecond suffix)
            p_iso = root / "iso_str.parquet"
            pd.DataFrame({
                "instrument": ["A", "A", "A", "A"],
                "datetime": [
                    "2024-04-09T23:59:59",
                    "2024-04-10T00:00:00",
                    "2024-04-11T23:59:59.999999999",
                    "2024-04-12T00:00:00",
                ],
                "close": [1.0, 2.0, 3.0, 4.0],
            }).to_parquet(p_iso, index=False)
            cat.register_parquet("test/iso_str", p_iso, frequency="1m", date_encoding="iso")
            df = self._assert_range_and_batches_equal(
                reader, "test/iso_str", fields=["close"], start_date="2024-04-10", end_date="2024-04-11"
            )
            self.assertListEqual(df["close"].tolist(), [2.0, 3.0])

            # 5. Non-ISO string dates (safely post-filtered without broken string pushdown)
            p_noniso = root / "non_iso_str.parquet"
            pd.DataFrame({
                "instrument": ["A", "A", "A", "A"],
                "trading_date": ["2024/04/09", "2024/04/10", "2024/04/11", "2024/04/12"],
                "close": [1.0, 2.0, 3.0, 4.0],
            }).to_parquet(p_noniso, index=False)
            cat.register_parquet("test/non_iso_str", p_noniso, frequency="1d")
            df = self._assert_range_and_batches_equal(
                reader, "test/non_iso_str", fields=["close"], start_date="2024-04-10", end_date="2024-04-11"
            )
            self.assertListEqual(df["close"].tolist(), [2.0, 3.0])

            # 6. Explicitly declared YYYYMMDD integer-encoded dates
            p_int = root / "int_yyyymmdd.parquet"
            pd.DataFrame({
                "instrument": ["A", "A", "A", "A"],
                "trading_date": np.array([20240409, 20240410, 20240411, 20240412], dtype=np.int32),
                "close": [1.0, 2.0, 3.0, 4.0],
            }).to_parquet(p_int, index=False)
            cat.register_parquet("test/int_ymd", p_int, frequency="1d", date_encoding="yyyymmdd")
            df = self._assert_range_and_batches_equal(
                reader, "test/int_ymd", fields=["close"], start_date="2024-04-10", end_date="2024-04-11"
            )
            self.assertListEqual(df["close"].tolist(), [2.0, 3.0])

    def test_projection_without_filter_columns_still_filters_and_strips_temp_cols(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bars.parquet"
            pd.DataFrame({
                "instrument": ["A", "B", "A", "B"],
                "trading_date": ["2024/04/10", "2024/04/10", "2024/04/11", "2024/04/11"],
                "close": [10.0, 20.0, 30.0, 40.0],
            }).to_parquet(p, index=False)
            cat = DataCatalog(adapter_mode="parquet")
            cat.register_parquet("custom/bars", p, frequency="1d")
            reader = DataReader(cat)

            # Request ONLY ["close"] (omitting instrument & trading_date) via low-level adapter
            meta = cat.get_dataset("custom/bars")
            df_r = cat.adapter.read_range(
                meta,
                columns=["close"],
                instruments=["B"],
                start_date="2024-04-11",
                end_date="2024-04-11",
            )
            self.assertListEqual(list(df_r.columns), ["close"])
            self.assertListEqual(df_r["close"].tolist(), [40.0])

            batches = list(
                cat.adapter.read_batches(
                    meta,
                    columns=["close"],
                    instruments=["B"],
                    start_date="2024-04-11",
                    end_date="2024-04-11",
                    batch_size=1,
                )
            )
            df_b = pd.concat(batches, ignore_index=True)
            pd.testing.assert_frame_equal(df_r, df_b)

    def test_real_freequantdb_catalog_v6_full_compatibility(self):
        if not REAL_FQDB_CATALOG.is_dir():
            self.skipTest("Local FreeQuantDB/catalog not present")
        cat = DataCatalog(catalog_root=REAL_FQDB_CATALOG)
        datasets = cat.list_datasets()
        self.assertGreaterEqual(len(datasets), 15)
        by_id = {d.dataset_id: d for d in datasets}

        # Stock 1d & 1m: annual + monthly + daily packages, daily_rows trading_days, period_states empty dates
        for ds_id in ("cn/stock/base/1d", "cn/stock/base/1m", "cn/future/base/1m", "cn/index/base/1d"):
            self.assertIn(ds_id, by_id)
            meta = by_id[ds_id]
            pkgs = cat.list_periods(ds_id)
            kinds = {p.period_kind for p in pkgs}
            self.assertTrue({"year", "month", "day"}.issubset(kinds), f"{ds_id} missing period kinds: {kinds}")
            self.assertGreater(meta.empty_periods, 0, f"{ds_id} should recognize period_states==0 empty dates")
            self.assertGreater(len(cat.trading_days(ds_id)), 1000)

        # Finance statement: 300+ fields, groups, disclosed_on + report_period_end
        fin = by_id["cn/stock/finance/statement"]
        self.assertTrue(fin.is_financial)
        self.assertEqual(fin.disclosed_column, "disclosed_on")
        self.assertEqual(fin.report_period_column, "report_period_end")
        self.assertGreater(len(fin.fields), 200)
        self.assertIn("balance", fin.groups)
        self.assertIn("income", fin.groups)

        # Event dataset
        evt = by_id["cn/stock/info/event"]
        self.assertTrue(evt.is_event)

    def test_mixed_fqdb_and_custom_parquet_without_close_field(self):
        """Factor computes purely from volume (FQDB) + custom sentiment (Parquet) without close/returns."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cat_root = root / "catalog"
            data_root = root / "data"
            ds_cat = cat_root / "cn/stock/base/1d"
            ds_pq = data_root / "cn/stock/base/1d/2024"
            ds_cat.mkdir(parents=True)
            ds_pq.mkdir(parents=True)

            dates = ["2024-04-08", "2024-04-09", "2024-04-10", "2024-04-11", "2024-04-12"]
            syms = ["000001.SZ", "600000.SH", "600519.SH"]
            rows = [
                {"instrument": s, "trading_date": d, "volume": float(1000 * (i + 1) + 100 * j)}
                for j, d in enumerate(dates)
                for i, s in enumerate(syms)
            ]
            pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows)), ds_pq / "2024.parquet")
            (cat_root / "index.json").write_text(
                json.dumps({"schema_version": 6, "datasets": ["cn/stock/base/1d/index.json"], "packages": ["cn/stock/base/1d/2024/2024.parquet.json"]}),
                encoding="utf-8",
            )
            (ds_cat / "index.json").write_text(
                json.dumps({"schema_version": 6, "instrument_column": "instrument", "time_column": "trading_date", "fields": ["instrument", "trading_date", "volume"]}),
                encoding="utf-8",
            )
            (ds_cat / "schema.json").write_text(
                json.dumps({"schema_version": 1, "fields": {"instrument": {"type": "string"}, "trading_date": {"type": "string"}, "volume": {"type": "float64"}}}),
                encoding="utf-8",
            )
            (ds_cat / "2024").mkdir(parents=True)
            (ds_cat / "2024/2024.parquet.json").write_text(
                json.dumps({"start_date": dates[0], "end_date": dates[-1], "rows": len(rows), "daily_rows": {d: len(syms) for d in dates}}),
                encoding="utf-8",
            )

            sent_pq = root / "custom_sentiment.parquet"
            s_rows = [
                {"instrument": s, "trading_date": d, "sentiment": float(0.1 * (i + 1) + 0.05 * j)}
                for j, d in enumerate(dates)
                for i, s in enumerate(syms)
            ]
            pd.DataFrame(s_rows).to_parquet(sent_pq, index=False)

            cat = DataCatalog(catalog_root=cat_root, data_root=data_root)
            cat.register_parquet("custom/sentiment/1d", sent_pq, frequency="1d")

            class VolumeSentimentFactor(PythonIndicator):
                def __init__(self):
                    super().__init__()
                    self.warm_up_period = 2

                def update(self, bar):
                    v = self.ts.mean(bar.volume, 2)
                    if not self.is_ready:
                        return False
                    self.value = self.cs.rank_unit(self.multiply(v, bar.sentiment))
                    return True

            res = compute_factor(
                VolumeSentimentFactor(),
                {"frequency": "1d", "start_date": "2024-04-10", "end_date": "2024-04-12", "universe": "ALL_A"},
                {"fields": {"volume": "cn/stock/base/1d/volume", "sentiment": "custom/sentiment/1d/sentiment"}},
                catalog=cat,
                keep_warmup_rows=False,
            )
            self.assertEqual(res.publication_count, 3)
            self.assertGreater(res.native_stats["total_native_calls"], 0)
            self.assertTrue(np.all(np.isfinite(res.values)))


    def test_05_factor_bridge_and_data_handler_preserve_auto_axis_and_date_encoding(self):
        from factorpool.data.factor_bridge import build_catalog_from_config
        from services.data_service.data_handler import DataServiceHandler

        with tempfile.TemporaryDirectory() as tmp:
            pq_path = Path(tmp) / "int_yyyymmdd.parquet"
            df = pd.DataFrame({
                "instrument": ["000001.SZ", "000001.SZ", "600000.SH", "600000.SH"],
                "trading_date": [20240506, 20240507, 20240506, 20240507],
                "close": [10.0, 10.5, 8.0, 8.2],
            })
            df.to_parquet(pq_path, index=False)

            # Inline datasets in config must keep AUTO_AXIS when columns are omitted and forward date_encoding
            cat = build_catalog_from_config({
                "datasets": [
                    {
                        "dataset_id": "custom/inline_int/1d",
                        "path": str(pq_path),
                        "frequency": "1d",
                        "date_encoding": "yyyymmdd",
                    }
                ],
                "parquet_path": str(pq_path),
                "dataset": "custom/primary_int/1d",
                "date_encoding": "yyyymmdd",
            })
            meta_inline = cat.get_dataset("custom/inline_int/1d")
            self.assertEqual(meta_inline.instrument_column, "instrument")
            self.assertEqual(meta_inline.date_encoding, "yyyymmdd")
            reader = DataReader(cat)
            out, _ = reader.read("custom/inline_int/1d", fields=["close"], start_date="2024-05-07", end_date="2024-05-07")
            self.assertEqual(len(out), 2)
            self.assertEqual(sorted(out["instrument"].tolist()), ["000001.SZ", "600000.SH"])

            # DataServiceHandler must also forward date_encoding
            handler = DataServiceHandler(catalog=DataCatalog(adapter_mode="parquet"))
            reg = handler.register_dataset({
                "dataset_id": "custom/rpc_int/1d",
                "path": str(pq_path),
                "frequency": "1d",
                "date_encoding": "yyyymmdd",
            })
            self.assertTrue(reg["registered"])
            self.assertEqual(handler.catalog.get_dataset("custom/rpc_int/1d").date_encoding, "yyyymmdd")
            prev = handler.preview({
                "dataset": "custom/rpc_int/1d",
                "fields": ["close"],
                "start_date": "2024-05-07",
                "end_date": "2024-05-07",
            })
            self.assertEqual(prev["row_count"], 2)


if __name__ == "__main__":
    unittest.main()
