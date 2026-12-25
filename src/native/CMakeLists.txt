cmake_minimum_required(VERSION 3.28)
project(factorpool_research LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(Threads REQUIRED)
add_subdirectory(market)
Python3_add_library(_factorpool_native MODULE
  module.cpp
  analysis.cpp
  statistics.cpp
  portfolios.cpp
  decay.cpp
  research_input.cpp
  alpha_targets.cpp
  series_transforms.cpp
  unified_ops.cpp
  brain_temporal.cpp
  brain_cross.cpp
  calendar_window.cpp
  sim_engine.cpp
  data/native_store.cpp
  data/parquet_reader.cpp
  data/redis_cache.cpp
  compute/compute_graph.cpp
)
target_link_libraries(_factorpool_native PRIVATE Threads::Threads factorpool_market_core)
target_compile_options(_factorpool_native PRIVATE -O3 -Wall -Wextra -Wpedantic)

# Standalone C++ unit tests for BrainTemporal (no external SDK required).
add_executable(factorpool_brain_temporal_tests
  tests/brain_temporal_test.cpp brain_temporal.cpp)
target_include_directories(factorpool_brain_temporal_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(factorpool_brain_temporal_tests PRIVATE
  -Wall -Wextra -Wpedantic -Werror -UNDEBUG)

# Optional external Indicator SDK bridge when FT_ROOT/FT_BUILD are provided.
if(FT_ROOT AND FT_BUILD)
  Python3_add_library(_factorpool_operators MODULE
    operator_binding.cpp operator_program.cpp operator_kernels.cpp asof_matrix.cpp
    calendar_window.cpp brain_temporal.cpp brain_cross.cpp)
  target_include_directories(_factorpool_operators PRIVATE
    "${FT_ROOT}/engine-core-cpp/mods/sys_indicator/include"
    "${FT_ROOT}/engine-core-cpp/mods/sys_indicator/src/batch_program")
  target_link_libraries(_factorpool_operators PRIVATE
    "${FT_BUILD}/native/abi/libfactortrader_c.so" Threads::Threads factorpool_market_core)
  target_compile_options(_factorpool_operators PRIVATE -O3 -Wall -Wextra -Wpedantic)
endif()
