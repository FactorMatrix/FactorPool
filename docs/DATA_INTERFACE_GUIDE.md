# FactorPool 通用数据接口与因子计算架构指南

## 1. 核心定位与架构
FactorPool 仅负责**数据读取、财务与时序计算、通用因子计算、回测及结果管理**：
- **默认来源但不强绑定**：FreeQuantDB（FQDB）作为默认数据目录来源，FactorPool 兼容其 Catalog v6 与 Parquet 规范，但**不强制安装 `fqdb` SDK**，也不包含任何数据下载、发布、做种或后台同步服务。
- **通用 Parquet 接入**：任何符合规范的本地单文件 Parquet、多文件列表、目录或 Hive 分区目录均可直接注册并参与计算、因子研究、回测与导出。
- **统一数据访问层**：所有数据源均通过 `DataAdapter` -> `DataCatalog` -> `DataReader` 统一抽象，上层计算引擎（`ComputeEngine`）、PIT、历史偏移、因子桥接（`FactorBridge`）与因子计算引擎（`FactorComputeEngine`）完全不感知底层数据来源。
- **统一因子计算内核**：所有日频、分钟及多周期因子计算入口（`entry.py`、`multi_freq_engine.py`、`runner.py`、`simulation.py`）均统一路由至 `FactorComputeEngine` 与 C++20 Native 66 算子内核（`_factorpool_native`），彻底消除重复算子与旧版执行栈。

## 2. 核心目录结构
```text
src/factorpool/
├── data/
│   ├── __init__.py          # 统一导出
│   ├── adapter.py           # 通用 DataAdapter 协议、DatasetMetadata、ParquetDatasetConfig、CompositeDataAdapter
│   ├── catalog.py           # 统一数据集及字段目录管理（支持 FQDB Catalog v6 自动发现 + 自定义 Parquet 动态注册）
│   ├── reader.py            # 统一数据读取接口（列裁剪、谓词下推、分区筛选、批量流式读取 read_batches）
│   ├── adapters/
│   │   ├── __init__.py
│   │   ├── _arrow_io.py     # 统一 Arrow [start, next_day) 日期过滤、临时列投影与分批读取
│   │   ├── parquet.py       # 通用 Parquet 适配器（基于 PyArrow Dataset，支持 date_encoding）
│   │   └── fqdb.py          # FQDB 本地 Catalog v6 适配器（无 SDK 直读，复用 _arrow_io）
│   ├── calendar.py          # 交易日历、交易时段（SessionSpec）与按频率预热窗口
│   ├── alignment.py         # 显式多数据集对齐（防静默笛卡尔膨胀）
│   ├── semantics.py         # 字段语义分类（拒绝猜测未知财务语义，支持显式配置）
│   ├── factor_bridge.py     # 多频率因子数据面板加载与分块流式迭代（支持动态标的与 PIT 日内披露可用性）
│   ├── pit.py               # 财务时点（PIT）与版本管理（支持披露时刻可用性约束）
│   └── errors.py            # 结构化错误码
├── compute/                 # 基础数据与财务口径计算引擎
├── consolidators/           # LEAN 风格独立聚合器（base.py / time.py / calendar.py）
├── factor_engine.py         # 统一解耦的通用因子计算引擎（支持流式分块 Parquet 输出与跨块状态保持）
├── entry.py                 # LEAN 风格 PythonIndicator 基类与多聚合器注册
├── native_ops.py            # 66 个 C++20 原生算子统一桥接（_factorpool_native）
├── operator_frontend.py     # BRAIN 风格 66 算子前端元数据与校验
├── multi_freq_engine.py     # 统一多频率仿真封装（委托 FactorComputeEngine）
├── runner.py                # 因子脚本加载与执行器（统一委托 FactorComputeEngine）
├── config.py / settings.py  # 三层 Config 与前端 Workspace Settings 规范定义
├── script.py                # 三层 Config（settings / data / factor）解析与前端覆盖合并
└── simulation.py            # 回测与信号衰减（衰减路径统一复用 _factorpool_native）

src/native/                  # C++20 高性能算子内核（_factorpool_native：66 算子 + FastRollingNode + 截面算子）
src/examples/scripts/        # 标准三层 Config 因子示例（daily / minute / partial_override / timed_minute）
tools/benchmark_factor_engine.py  # 全市场 5,000 股日频 10 年与分钟 1 月/1 年/10 年性能基准脚本
```

## 3. 使用示例

### 3.1 无 FQDB Catalog / 无 SDK，直接注册本地 Parquet
```python
from factorpool.data import DataCatalog, DataReader, FieldSemantics
from factorpool.compute import ComputeEngine, ComputeFieldSpec, ComputeRequest, FinancialBasis

catalog = DataCatalog(adapter_mode="parquet")

# 1. 注册单个日频行情 Parquet
catalog.register_parquet("custom/stock/1d", "/data/bars.parquet", frequency="1d", market="cn", asset="stock")

# 2. 注册 Hive 分区目录
catalog.register_parquet("custom/stock/hive", "/data/bars_partitioned/", frequency="1d", partitioning="hive")

# 3. 注册无标的列的宏观数据
catalog.register_parquet("macro/cpi", "/data/cpi.parquet", frequency="1M", instrument_column=None, date_column="date")

# 4. 注册无标的列且无时间列的静态映射表
catalog.register_parquet("ref/sectors", "/data/sectors.parquet", frequency="static", instrument_column=None, time_column=None)

# 4b. 注册整型 YYYYMMDD 日期列的 Parquet（显式声明 date_encoding，不猜测）
catalog.register_parquet("custom/int_bars/1d", "/data/int_bars.parquet", frequency="1d", date_column="trade_dt", date_encoding="yyyymmdd")

# 5. 注册财务 Parquet（显式声明字段语义，不猜测）
catalog.register_parquet(
    "custom/finance/1Q",
    "/data/financials.parquet",
    frequency="1Q",
    is_financial=True,
    field_semantics={
        "revenue": FieldSemantics.CUMULATIVE_FLOW,
        "total_assets": FieldSemantics.POINT_STOCK,
    },
)

# 批量流式读取（列裁剪 + 谓词下推 + 分区筛选）
reader = DataReader(catalog)
for batch_df in reader.read_batches("custom/stock/hive", fields=["close"], start_date="2024-01-01", batch_size=65536):
    ...
```

### 3.2 与默认 FQDB Catalog 混合使用
```python
catalog = DataCatalog(catalog_root="/path/to/fqdb/catalog", data_root="/path/to/fqdb/data")
catalog.register_parquet("macro/cpi", "/data/cpi.parquet", frequency="1d", instrument_column=None, date_column="date")
# 上层 ComputeEngine 与 FactorComputeEngine 自动完成对齐与表达式计算
```

### 3.3 统一因子计算与流式分块 Parquet 输出
```python
from datetime import timedelta
from factorpool import PythonIndicator, TimePeriodConsolidator, compute_factor

class MinuteMomentumFactor(PythonIndicator):
    def __init__(self, period: int = 10):
        super().__init__()
        self.period = period
        self.warm_up_period = period
        self.register_consolidator(TimePeriodConsolidator(timedelta(minutes=5)), self.on_5m)

    def on_5m(self, bar):
        mom = self.ts.zscore(bar.close, self.period)
        if not self.is_ready:
            return False
        self.value = self.cs.rank_unit(mom)
        return True

result = compute_factor(
    MinuteMomentumFactor(10),
    settings={"frequency": "1m", "start_date": "2024-01-02", "end_date": "2024-12-31", "universe": "ALL_A"},
    data={"fields": {"open": "cn/stock/base/1m/open", "high": "cn/stock/base/1m/high",
                     "low": "cn/stock/base/1m/low", "close": "cn/stock/base/1m/close",
                     "volume": "cn/stock/base/1m/volume"}},
    catalog=catalog,
    chunk_days=10,
    keep_warmup_rows=False,
    output_parquet_path="/tmp/minute_momentum.parquet",
    collect_in_memory=False,
)
```

### 3.4 标准三层 Config 示例
`src/examples/scripts/` 提供 4 个标准三层配置（`settings` / `data` / `factor`）因子示例：
- `daily_factor.py`：标准日频因子示例
- `minute_factor.py`：分钟线 + 独立 `TimePeriodConsolidator` 聚合示例
- `partial_override_factor.py`：前端 Workspace 配置与 Python 代码局部覆盖示例
- `timed_minute_factor.py`：自定义盘中发布时间点（`CalendarConsolidator` / 定时发布）示例

## 4. 服务与前端接口
通过现有 gRPC `DataService` 与 Java 网关统一提供（不维护独立 FastAPI 服务）：
- `GET /api/data/catalog` -> `DataService.DataCatalog`
- `POST /api/data/register` -> `DataService.DataRegister`
- `POST /api/data/unregister` -> `DataService.DataUnregister`
- `POST /api/data/preview` -> `DataService.DataPreview`
- `POST /api/data/compute` -> `DataService.DataCompute`
- `POST /api/data/export` -> `DataService.DataExport`

## 5. 关键约束
- **严格禁止猜测未知财务语义**：未显式配置或无法从 Schema 唯一确定的财务字段标记为 `unknown`，请求 `_ttm`/`_mrq` 等财务口径时明确报错 `UNSUPPORTED_FIELD_SEMANTICS`。
- **不强制导入 PostgreSQL**：原始 Parquet 可直接通过 `DataReader`、`ComputeEngine` 与 `FactorComputeEngine` 参与计算与输出；PostgreSQL 高性能计算矩阵与 Redis 缓存按需保留，用于大规模因子矩阵加速。
- **有界内存流式计算**：长周期分钟级全市场计算应启用 `chunk_days` + `output_parquet_path` + `collect_in_memory=False`，避免历史因子矩阵在内存中累积。
