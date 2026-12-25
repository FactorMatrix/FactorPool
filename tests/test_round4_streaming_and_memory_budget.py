"""Round 4 tests: Chunked StreamingComputeSession parity (EMA, rolling, decay, corr, CSE,
chunked SimSession backtest, dynamic rescaling) and unified global memory budget enforcement.
"""
from __future__ import annotations

import array
import gc
import math
import struct

import pytest

import _factorpool_native as native
from factorpool.native_sdk import cs, field, ts


def _unpack(raw: bytes) -> list[float]:
    return list(struct.unpack(f"<{len(raw) // 8}d", raw))


def _make_dense_dataset(
    timestamps: list[int],
    symbols: list[str],
    close_flat: list[float],
    vol_flat: list[float],
    *,
    dataset_id: str = "stream_test",
    data_version: str = "v1",
):
    T = len(timestamps)
    N = len(symbols)
    ts_arr = array.array("q", timestamps)
    day_arr = array.array("q", timestamps)
    c_arr = array.array("d", close_flat)
    v_arr = array.array("d", vol_flat)
    mask = bytes([1] * (T * N))
    return native.native_dataset_from_dense(
        timestamps=ts_arr,
        symbols=symbols,
        fields={"close": c_arr, "volume": v_arr},
        trading_day_ids=day_arr,
        is_intraday=False,
        dataset_id=dataset_id,
        data_version=data_version,
    )


def _generate_synthetic_panel(T: int, N: int):
    symbols = [f"SYM{i:03d}" for i in range(N)]
    timestamps = [20240101 + t for t in range(T)]
    close_flat = []
    vol_flat = []
    for t in range(T):
        for s in range(N):
            # Smooth oscillating prices + occasional NaN to test missing-value parity
            if t == 11 and s == 2:
                close_flat.append(float("nan"))
            else:
                close_flat.append(10.0 + 0.3 * s + math.sin((t + 1) * 0.25 + s) * 1.5 + 0.05 * t)
            vol_flat.append(1000.0 + 50.0 * s + (t % 7) * 80.0)
    return timestamps, symbols, close_flat, vol_flat


def _assert_vec_close(a: list[float], b: list[float], tol: float = 1e-11):
    assert len(a) == len(b)
    for i, (x, y) in enumerate(zip(a, b)):
        if math.isnan(x) and math.isnan(y):
            continue
        assert math.isfinite(x) and math.isfinite(y), f"Mismatch at {i}: {x} vs {y}"
        assert abs(x - y) <= tol * max(1.0, abs(x), abs(y)), f"Mismatch at {i}: {x} vs {y}"


@pytest.mark.parametrize("chunk_size", [7, 13, 25])
def test_streaming_cse_parity_with_full_batch(chunk_size):
    T, N = 60, 8
    timestamps, symbols, close_flat, vol_flat = _generate_synthetic_panel(T, N)
    ds_full = _make_dense_dataset(timestamps, symbols, close_flat, vol_flat)

    # Shared subexpression: ts.mean(close, 5) reused across multiple factors
    shared_ma5 = ts.mean(field("close"), 5)
    exprs = [
        cs.rank(shared_ma5 - field("close")).ast,
        ts.ema(field("close"), 10).ast,
        ts.decay_linear(shared_ma5, 6).ast,
        ts.std_dev(field("close"), 8).ast,
        ts.corr(field("close"), field("volume"), 10).ast,
        cs.zscore(ts.min(field("close"), 7) + ts.max(field("close"), 7)).ast,
    ]

    eng_full = native.native_engine_create()
    full_bytes = native.native_engine_eval_batch(eng_full, ds_full, exprs)
    full_vecs = [_unpack(b) for b in full_bytes]

    # Now evaluate strictly chunk-by-chunk (NEVER passing full T*N matrix)
    eng_stream = native.native_engine_create()
    sess = native.native_stream_session_create(eng_stream, symbols, exprs)
    info0 = native.native_stream_session_info(sess)
    assert info0["nodes_after_cse"] < info0["nodes_requested"]  # CSE deduplicated shared_ma5
    assert info0["rolling_state_bytes"] > 0

    stream_accum = [[] for _ in exprs]
    for start in range(0, T, chunk_size):
        end = min(T, start + chunk_size)
        ds_chunk = _make_dense_dataset(
            timestamps[start:end],
            symbols,
            close_flat[start * N : end * N],
            vol_flat[start * N : end * N],
            dataset_id=f"chunk_{start}",
        )
        chunk_bytes = native.native_stream_session_step(sess, ds_chunk)
        assert len(chunk_bytes) == len(exprs)
        for k, raw in enumerate(chunk_bytes):
            stream_accum[k].extend(_unpack(raw))

    info_end = native.native_stream_session_info(sess)
    assert info_end["total_bars"] == T
    assert info_end["chunks_processed"] == math.ceil(T / chunk_size)

    for k in range(len(exprs)):
        _assert_vec_close(stream_accum[k], full_vecs[k], tol=1e-11)


def test_streaming_compute_into_streaming_backtest_parity():
    """Verify full chunked factor evaluation -> chunked SimSession backtest matches single-shot."""
    T, N = 50, 10
    timestamps, symbols, close_flat, vol_flat = _generate_synthetic_panel(T, N)
    ds_full = _make_dense_dataset(timestamps, symbols, close_flat, vol_flat)
    full_ret = _unpack(native.native_dataset_get_returns(ds_full))

    expr = cs.rank(ts.ema(field("close"), 6) - ts.mean(field("close"), 12)).ast
    sim_cfg = {
        "delay": 1,
        "decay": 4,
        "truncation": 0.1,
        "neutralization": "MARKET",
        "quantiles": 5,
        "horizons": [1, 5],
    }

    eng = native.native_engine_create()
    ref_bt = native.native_engine_eval_and_backtest(eng, ds_full, [expr], sim_cfg)[0]

    # Stream in chunks of 11 bars into both StreamingComputeSession and SimSession
    eng_s = native.native_engine_create()
    csess = native.native_stream_session_create(eng_s, symbols, [expr])
    ssess = native.sim_session_create(N, sim_cfg)

    chunk_size = 11
    for start in range(0, T, chunk_size):
        end = min(T, start + chunk_size)
        ds_chunk = _make_dense_dataset(
            timestamps[start:end],
            symbols,
            close_flat[start * N : end * N],
            vol_flat[start * N : end * N],
        )
        cT = end - start
        fac_chunk_bytes = native.native_stream_session_step(csess, ds_chunk)[0]
        fac_2d = memoryview(fac_chunk_bytes).cast("d", (cT, N))
        ret_2d = memoryview(array.array("d", full_ret[start * N : end * N])).cast("B").cast("d", (cT, N))
        mask_bytes = bytes(0 if math.isnan(x) else 1 for x in close_flat[start * N : end * N])
        mask_2d = memoryview(mask_bytes).cast("B", (cT, N))
        day_1d = memoryview(array.array("q", timestamps[start:end]))
        mkt_chunk = native.sim_prepare_market(ret_2d, mask_2d, day_1d)
        pub_1d = memoryview(bytes([1] * cT))
        native.sim_session_step(ssess, mkt_chunk, fac_2d, pub_1d, pub_1d)

    stream_bt = native.sim_session_finalize(ssess)
    assert set(stream_bt.keys()) == set(ref_bt.keys())
    for k, v in ref_bt.items():
        if isinstance(v, (int, float)):
            sv = stream_bt[k]
            if math.isnan(v) and math.isnan(sv):
                continue
            assert math.isclose(sv, v, rel_tol=1e-10, abs_tol=1e-10), f"{k}: stream={sv} vs ref={v}"
        elif isinstance(v, dict):
            for sk, sv_ref in v.items():
                if isinstance(sv_ref, (int, float)):
                    sv_got = stream_bt[k][sk]
                    if math.isnan(sv_ref) and math.isnan(sv_got):
                        continue
                    assert math.isclose(sv_got, sv_ref, rel_tol=1e-10, abs_tol=1e-10), (
                        f"{k}.{sk}: stream={sv_got} vs ref={sv_ref}"
                    )


def test_streaming_rescale_ex_dividend():
    symbols = ["A", "B"]
    eng = native.native_engine_create()
    sess = native.native_stream_session_create(eng, symbols, [ts.mean(field("close"), 2).ast])

    # Chunk 1: close = [100, 20]
    ds1 = _make_dense_dataset([1], symbols, [100.0, 20.0], [100.0, 100.0])
    native.native_stream_session_step(sess, ds1)

    # Stock A splits 2-for-1 (scale history by 0.5 -> 50.0)
    native.native_stream_session_rescale(sess, [0], [0.5], [False])

    # Chunk 2: post-split close = [52, 22] -> mean for A should be (50 + 52)/2 = 51.0
    ds2 = _make_dense_dataset([2], symbols, [52.0, 22.0], [100.0, 100.0])
    out = _unpack(native.native_stream_session_step(sess, ds2)[0])
    assert math.isclose(out[0], 51.0, rel_tol=1e-12)
    assert math.isclose(out[1], 21.0, rel_tol=1e-12)


def test_global_memory_budget_eviction_and_raii_release():
    T, N = 40, 20  # 1 factor = 40 * 20 * 8 = 6400 bytes
    timestamps, symbols, close_flat, vol_flat = _generate_synthetic_panel(T, N)
    ds = _make_dense_dataset(timestamps, symbols, close_flat, vol_flat)
    ds_bytes = native.native_dataset_info(ds)["memory_bytes"]

    # Budget fits dataset + ~2 cached factors, forcing eviction when more are added or rolling states grow
    budget = ds_bytes + 15000
    eng = native.native_engine_create(memory_budget_mb=budget / (1024.0 * 1024.0))
    native.native_engine_track_dataset(eng, ds)

    exprs = [
        ts.mean(field("close"), 3).ast,
        ts.mean(field("close"), 4).ast,
        ts.mean(field("close"), 5).ast,
    ]
    native.native_engine_eval_batch(eng, ds, exprs)
    st = native.native_engine_stats(eng)
    assert st["datasets_bytes"] == ds_bytes
    assert st["total_tracked_bytes"] <= budget
    assert st["cache_evictions"] >= 1

    # Creating a streaming session adds rolling_state_bytes and triggers eviction if needed
    sess = native.native_stream_session_create(eng, symbols, [ts.mean(field("close"), 20).ast])
    st_with_sess = native.native_engine_stats(eng)
    assert st_with_sess["rolling_state_bytes"] > 0
    assert st_with_sess["total_tracked_bytes"] <= budget + st_with_sess["rolling_state_bytes"]

    # Dropping the session releases rolling_state_bytes back to 0 via RAII
    del sess
    gc.collect()
    st_after = native.native_engine_stats(eng)
    assert st_after["rolling_state_bytes"] == 0
