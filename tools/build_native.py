#!/usr/bin/env python3
"""Build the unified C++20 _factorpool_native Python extension in-place.

Compiles module.cpp + analysis/statistics/portfolios/decay/research_input/
alpha_targets/series_transforms + unified_ops/brain_temporal/brain_cross/
calendar_window into src/factorpool/_factorpool_native<EXT_SUFFIX>.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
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
]


def build(verbose: bool = True) -> Path:
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        raise RuntimeError("No C++20 compiler (g++ or clang++) found in PATH")

    include_dir = sysconfig.get_path("include")
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out_path = OUT_DIR / f"_factorpool_native{ext_suffix}"

    cmd = [
        cxx,
        "-O3",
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
    return out_path


if __name__ == "__main__":
    build(verbose=True)
