# FactorPool FQDB 数据接入与基础计算实现说明（V1.0）

本文档说明 `feat/fqdb-compute-standard` 分支中落地的 FreeQuantDB（FQDB）直接接入层、基础财务与时序计算引擎、导出器、HTTP 工作台 API 及错误码契约。

## 1. 模块目录

```text
src/factorpool/
├── fqdb/
│   ├── errors.py        # 统一错误码与结构化异常 FactorPoolComputeError
│   ├── semantics.py     # 基于 FQDB schema.json 的字段语义分类
│   ├── catalog.py       # Catalog v6 发现、可用性检查与本地 Parquet 直读
│   └── query.py         # 统一数据访问层（原始查询、PIT 财务加载、多数据集显式对齐）
├── compute/
│   ├── spec.py          # 结构化计算配置、后缀规则、0 起始偏移与规范命名
│   ├── financial.py     # PIT 财报口径（LF/MRQ/TTM/LYR/YTD）与期间偏移
│   ├── growth.py        # 增长率（YOY/QOQ/MOM，有符号分母、小数输出）
│   ├── expression.py    # AST 安全四则运算校验与求值（禁止 eval/函数调用）
│   ├── engine.py        # ComputeEngine 统一编排、覆盖反馈与 NULL 统计
│   └── http_api.py      # FastAPI 工作台路由（/api/fqdb/*）
└── exporters/
    └── exporter.py      # CSV / Parquet / Excel (.xlsx) / Stata (.dta) 导出
frontend/src/components/
└── ComputeWorkbench.vue # 挂载在 App.vue 数据页签的计算工作台
```

## 2. 标准错误码对照

| 错误码 | 触发场景 |
|---|---|
| `DATASET_NOT_FOUND` | 请求的数据集在当前 FQDB Catalog 中不存在 |
| `FIELD_NOT_FOUND` | 请求的字段不在数据集声明中 |
| `AMBIGUOUS_FIELD` | 多数据集关联存在未消歧的同名列 |
| `INVALID_FIELD_SEMANTICS` | 非数值/未知语义字段请求数值计算、存量字段请求 `_ytd`、累计流量 `_lf/_ytd` 请求 `_qoq` |
| `INVALID_COMPUTE_SPEC` | 未注册后缀、负数或小数偏移、非月频使用 `_mom`、非财务表使用财务口径 |
| `INVALID_EXPRESSION` | 四则运算语法错误、未注册变量或禁用语法（函数调用/条件/属性等） |
| `INVALID_ALIAS` | 非小写 `snake_case` 别名，或 Stata 导出字段超 32 字符/命中保留字 |
| `DUPLICATE_FIELD` | 输出字段名或表达式别名冲突 |
| `INVALID_QUERY` | 日期区间倒挂、无效分页、无标的数据集传标的过滤或不支持的导出格式 |
| `INVALID_ALIGNMENT` | 多数据集缺少显式关联键，或副表在关联键上存在同键多记录 |
| `DATA_NOT_AVAILABLE` | Catalog 已声明非空数据包但本地 Parquet 尚未下载（不自动下载） |
| `DATA_READ_ERROR` | Catalog 索引、包元数据或本地 Parquet 文件损坏/缺失声明列 |
| `PIT_UNAVAILABLE` | 严格 PIT 模式下数据集缺少 `report_period_end` / `disclosed_on` |
| `RESOURCE_LIMIT` | 查询结果超过行数上限 |
| `TASK_CANCELLED` | 任务被取消 |

## 3. 已知边界与部署集成说明

- **Java Spring 网关代理**：本次已提供 Python FastAPI 路由（`factorpool.compute.http_api:create_app`）与前端 Vue 组件（`ComputeWorkbench.vue`），后续在 `compose.yaml` 或 `backend/Api.java` 中将 `/api/fqdb/**` 转发至该服务即可在完整容器栈中直连。
- **真实数据验证范围**：Catalog 自动发现已在 `FactorMatrix/FreeQuantDB` 实际 15 个 Catalog v6 数据集上验证；Parquet 读取、PIT 修订隔离、口径计算、增长率、表达式与四格式导出已在符合 FQDB Catalog v6 结构的自动化测试夹具中全量验证。
