# FactorPool 统一 FQDB 数据与计算架构说明

## 1. 模块架构

FactorPool 以 FreeQuantDB (FQDB) 作为唯一原始数据源，通过统一的数据访问层服务于：
1. **因子研究与回测引擎**（`factorpool.runner`、`factorpool.data.factor_bridge` 及 PostgreSQL 计算矩阵）
2. **数据与 PIT 基础计算引擎**（`factorpool.compute` 与多格式导出 `factorpool.exporters`）
3. **现有服务与网关链路**（前端 `ComputeWorkbench` -> Java `Api.java` -> gRPC `DataService` -> Python `factorpool.data` / `factorpool.compute`）

```text
src/factorpool/
├── data/
│   ├── fqdb/              # FQDB 适配器层（优先复用 fqdb SDK，离线回退本地 Catalog v6 + PyArrow 谓词下推）
│   ├── catalog.py         # 统一数据集与字段发现
│   ├── reader.py          # 列裁剪与区间读取
│   ├── calendar.py        # 规范交易日历、分钟时间戳轴与月频偏移
│   ├── pit.py             # 财务时点 (PIT) 披露与修正版本隔离
│   ├── alignment.py       # 显式多数据集对齐与事件表重复键防护
│   ├── factor_bridge.py   # 因子研究引擎统一数据桥接
│   ├── semantics.py       # 字段流量/存量/比率语义规则
│   └── errors.py          # 15 个结构化错误码与异常契约
├── compute/
│   ├── spec.py            # 强类型计算配置与后缀校验
│   ├── result.py          # 计算结果与预览模型
│   ├── financial.py       # FactorPool 标准财务口径 (_lf/_mrq/_ttm/_lyr/_ytd)
│   ├── lag.py             # 通用非财务序列历史偏移 (_n)，自动向前回读
│   ├── growth.py          # 增长率 (_yoy/_qoq/_mom)
│   ├── expression.py      # 安全 AST 四则运算（禁 eval/函数/条件，强制 lowercase snake_case 别名）
│   └── engine.py          # 计算调度编排
└── exporters/
    └── exporter.py        # CSV / Parquet / Excel(.xlsx) / Stata(.dta) 导出
```

## 2. 接口链路（复用现有 gRPC 与 Java 网关）

无需部署独立 HTTP 服务，所有工作台接口通过现有 Java 网关与 gRPC `DataService` 透传：
- `GET /api/fqdb/catalog` -> `DataService.FqdbCatalog`
- `POST /api/fqdb/preview` -> `DataService.FqdbPreview`
- `POST /api/fqdb/compute` -> `DataService.FqdbCompute`
- `POST /api/fqdb/export` -> `DataService.FqdbExport`

## 3. 错误码速查

| 错误码 | 触发场景 |
| --- | --- |
| `DATASET_NOT_FOUND` | 请求的数据集在 Catalog 中不存在 |
| `FIELD_NOT_FOUND` | 请求的字段在目标数据集中不存在 |
| `AMBIGUOUS_FIELD` | 跨数据集字段引用存在歧义 |
| `INVALID_FIELD_SEMANTICS` | 对存量/比率/非数值/未知语义字段使用了不合法的口径或增长率 |
| `INVALID_COMPUTE_SPEC` | 财务口径用于非财务表，或频率与 `_qoq`/`_mom` 不匹配 |
| `INVALID_EXPRESSION` | 表达式含非四则运算语法、函数调用、条件分支或未声明引用 |
| `INVALID_ALIAS` | 别名不满足 `lowercase_snake_case` 或违反 Stata 变量名限制 |
| `DUPLICATE_FIELD` | 输出列名或表达式别名重复 |
| `INVALID_QUERY` | 日期区间倒挂或必要查询参数缺失 |
| `INVALID_ALIGNMENT` | 对齐键缺失或右表（如事件表）在对齐键上存在重复记录 |
| `DATA_NOT_AVAILABLE` | 所需周期包未在本地就绪（禁止自动下载） |
| `DATA_READ_ERROR` | 本地 Parquet 文件损坏或 Catalog JSON 无法解析 |
| `PIT_UNAVAILABLE` | 财务表缺少 `disclosed_on` 或 `report_period_end` |
| `RESOURCE_LIMIT` | 超出系统资源限制 |
| `TASK_CANCELLED` | 计算任务被取消 |
