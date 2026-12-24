# FactorPool 通用数据接口与计算规范指南

## 1. 核心定位与架构
FactorPool 仅负责**数据读取、财务与时序计算、因子研究、回测及结果管理**：
- **默认来源但不强绑定**：FreeQuantDB（FQDB）作为默认数据目录来源，FactorPool 兼容其 Catalog v6 与 Parquet 规范，但**不强制安装 `fqdb` SDK**，也不包含任何数据下载、发布、做种或后台同步服务。
- **通用 Parquet 接入**：任何符合规范的本地单文件 Parquet、多文件列表、目录或 Hive 分区目录均可直接注册并参与计算、因子研究、回测与导出。
- **统一数据访问层**：所有数据源均通过 `DataAdapter` -> `DataCatalog` -> `DataReader` 统一抽象，上层计算引擎（`ComputeEngine`）、PIT、历史偏移、Indicator、因子桥接（`load_factor_market`）与导出器完全不感知底层数据来源。

## 2. 数据层目录结构
```text
src/factorpool/data/
├── __init__.py          # 统一导出
├── adapter.py           # 通用 DataAdapter 协议、DatasetMetadata、ParquetDatasetConfig、CompositeDataAdapter
├── catalog.py           # 统一数据集及字段目录管理（支持 FQDB 自动发现 + 自定义 Parquet 动态注册）
├── reader.py            # 统一数据读取接口（列裁剪、谓词下推、分区筛选、批量流式读取 read_batches）
├── adapters/
│   ├── __init__.py
│   ├── parquet.py       # 通用 Parquet 适配器（基于 PyArrow Dataset）
│   └── fqdb.py          # FQDB 本地 Catalog v6 适配器（无 SDK 直读）与可选 SDK 适配器
├── calendar.py          # 交易日历与期间偏移
├── alignment.py         # 显式多数据集对齐（防静默笛卡尔膨胀）
├── semantics.py         # 字段语义分类（拒绝猜测未知财务语义，支持显式配置）
├── factor_bridge.py     # 因子计算与回测数据桥接（支持 FQDB 与自定义 Parquet）
├── pit.py               # 财务时点（PIT）与版本管理
└── errors.py            # 结构化错误码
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
# 上层 ComputeEngine 自动对 FQDB 股票行情与自定义宏观 Parquet 完成对齐与表达式计算
```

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
- **不强制导入 PostgreSQL**：原始 Parquet 可直接通过 `DataReader` 与 `ComputeEngine` 或 `load_factor_market` 参与计算与回测；PostgreSQL 高性能计算矩阵与 Redis 缓存按需保留，用于大规模因子矩阵加速。
