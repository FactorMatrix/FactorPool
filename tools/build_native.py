#!/usr/bin/env python3
"""Build the unified C++20 _factorpool_native and _factorpool_market extensions in-place.

Compiles module.cpp + analysis/statistics/portfolios/decay/research_input/
alpha_targets/series_transforms + unified_ops/brain_temporal/brain_cross/
calendar_window + sim_engine + data/{native_store,parquet_reader,redis_cache} +
compute/compute_graph + market/market.cpp into src/factorpool/_factorpool_native<EXT_SUFFIX>
and _factorpool_market<EXT_SUFFIX>.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NATIVE_DIR = ROOT / "src" / "native"
OUT_DIR = ROOT / "src" / "factorpool"

SOURCES = [
    "module.cpp",
    "analysis.cpp",
    "statistics.cpp",
    "portfolios.cpp",
    "decay.cpp",
    "research_input.cpp",
    "alpha_targets.cpp",
    "series_transforms.cpp",
    "unified_ops.cpp",
    "brain_temporal.cpp",
    "brain_cross.cpp",
    "calendar_window.cpp",
    "sim_engine.cpp",
    "data/native_store.cpp",
    "data/parquet_reader.cpp",
    "data/redis_cache.cpp",
    "compute/compute_graph.cpp",
    "market/market.cpp",
]

MARKET_SOURCES = [
    "market/market.cpp",
    "binding/market.cpp",
]


def build(verbose: bool = True) -> Path:
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        raise RuntimeError("No C++20 compiler (g++ or clang++) found in PATH")

    include_dir = sysconfig.get_path("include")
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out_path = OUT_DIR / f"_factorpool_native{ext_suffix}"
    market_path = OUT_DIR / f"_factorpool_market{ext_suffix}"

    cmd = [
        cxx,
        "-O3",
        "-fno-math-errno",
        "-std=c++20",
        "-shared",
        "-fPIC",
        "-pthread",
        "-Wall",
        "-Wextra",
        f"-I{include_dir}",
        f"-I{NATIVE_DIR}",
        *[str(NATIVE_DIR / src) for src in SOURCES],
        "-o",
        str(out_path),
    ]
    if verbose:
        print("Building _factorpool_native:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    if verbose:
        print(f"Built: {out_path}")

    market_cmd = [
        cxx,
        "-O3",
        "-fno-math-errno",
        "-std=c++20",
        "-shared",
        "-fPIC",
        "-Wall",
        "-Wextra",
        f"-I{include_dir}",
        f"-I{NATIVE_DIR / 'market'}",
        *[str(NATIVE_DIR / src) for src in MARKET_SOURCES],
        "-o",
        str(market_path),
    ]
    if verbose:
        print("Building _factorpool_market:", " ".join(market_cmd))
    subprocess.run(market_cmd, check=True)
    if verbose:
        print(f"Built: {market_path}")
    return out_path


if __name__ == "__main__":
    build(verbose=True)
