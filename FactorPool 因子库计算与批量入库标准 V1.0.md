# FactorPool 因子库计算与批量入库标准 V1.0

状态：正式设计标准。适用于 FactorPool 日频 Alpha 研究与批量认证；不代表 WorldQuant BRAIN 官方数值标准，也不代表现有代码已全部实现。

## 1. 总体原则

- 全历史计算、单窗口认证、跨股票池统一去重、每100个合格新因子发布一次。
- 因子表达式与回测配置分离；同一表达式可在不同股票池或配置下独立认证。
- 已发布因子不因后续候选更优秀而删除或覆盖。候选池允许动态竞争。
- 入库与实盘组合选择分离；历史认证不保证未来表现。

## 2. 时间、股票池与身份

提交区间为连续 N 个完整自然年，N≥3，无固定最大年限，但不得超出真实可用数据。起止日期为首年1月1日和末年12月31日（含），按交易日历取样。所有绩效、相关性、夏普提升均使用新候选的同一提交区间；取消2N及独立相关性窗口。

股票池可选，默认全市场（现有全市场标识 all_a_dynamic）。动态股票池必须使用当时可知的历史成分，禁止用当前成分回填。未具备合格数据提供者的指数或股票池应明确拒绝，不得静默替换。跨股票池直接比较各自原配置的日度 PnL，不要求旧因子重新换池。

factor_id 标识规范化源码及参数；simulation_id 标识 factor_id 与有效回测配置（股票池、延迟、衰减、中性化、截断、执行口径等）；数据快照、引擎版本、成本政策、标准版本作为可复现结果的版本键。相同配置和版本复用缓存；相同已发布 simulation_id 不重复计入新增100个，其他区间认证可另行记录。

全历史按时间顺序计算并保留预热及持仓连续性；截取区间时不重新初始化持仓、不人为增加首日建仓。新增交易日增量计算，历史修订生成新版本，不静默覆盖已发布证据。

## 3. 入库阈值

| 指标 | 条件 |
|---|---|
| Sharpe | > 1.25 |
| Fitness | > 1.00 |
| Turnover | > 0.01 且 < 0.70 |
| Max Weight | < 0.10 |
| Self-Correlation | 对每个比较对象，ρ < 0.70，或满足夏普提升豁免 |
| Sharpe Improvement | 同期新 Sharpe ≥ 1.10 × 旧 Sharpe（旧 Sharpe > 0） |

Returns、Drawdown、Margin、多空数量仅记录，不另设阈值。所有指标按整个提交区间计算，不要求逐年达标；判断使用未四舍五入的 Float64 数值。

## 4. 计算公式与数据口径

### 4.1 基础变量

T 为区间内应有交易日数，D=252 为固定年化系数；B>0 为固定总名义资金（gross book），B/2 为收益率基数；P_t 为日度金额 PnL，V_t 为当日买卖绝对成交金额之和，H_{t,i} 为标的持仓金额。所有日度记录以实际估值交易日为键，不使用信号日期代替。

现有 FactorPool 的 book_pnl_series 为按 B 归一化的日度 PnL，turnover_series 为按 B 归一化的成交额；若使用该接口，P_t=B×book_pnl_series[t]，V_t=B×turnover_series[t]。不得重复乘除 B。现有研究引擎不计佣金、滑点、税费，V1.0 默认沿用零成本研究口径；未来引入成本须统一扣减并版本化，不得混用。日频认证使用 horizon=1、现有 delay=1 执行约定。不得将复利 NAV 收益序列当作固定 book PnL。

日度收益率：

$$r_t=2P_t/B$$

### 4.2 Sharpe

$$\bar r=\frac{1}{T}\sum_{t=1}^T r_t$$

$$s_r=\sqrt{\frac{\sum_{t=1}^T(r_t-\bar r)^2}{T-1}}$$

$$Sharpe=\sqrt{252}\frac{\bar r}{s_r}$$

无风险利率为0，样本标准差 ddof=1；T<2 或标准差为0时无效，不允许以无穷大通过。

### 4.3 Returns

$$Returns=\frac{252}{T}\sum_{t=1}^T r_t$$

算术年化，不使用 CAGR。

### 4.4 Turnover

$$V_t=\sum_i|H^{target}_{t,i}-H^{drifted}_{t,i}|$$

$$Turnover=\frac{1}{T}\sum_{t=1}^T\frac{V_t}{B}$$

成交额使用实际调仓前价格漂移后的持仓与目标持仓差额，买卖均计入，不除以2；无调仓日为0，真实首次建仓计入，截取认证窗口不虚构建仓。

### 4.5 Fitness

$$Fitness=Sharpe\sqrt{\frac{|Returns|}{\max(Turnover,0.125)}}$$

Returns 与 Turnover 使用小数而非百分数。

### 4.6 Max Weight

$$w_{t,i}=\frac{|H_{t,i}|}{\sum_j|H_{t,j}|}$$

$$MaxWeight=\max_{t,i}w_{t,i}$$

采用执行后的目标持仓绝对金额占实际总绝对持仓的比例；空仓且状态已知时为0，缺失持仓无效。截断导致总敞口不足时仍按实际总绝对持仓归一化，不把配置中的 truncation 值直接当作实测 Max Weight。

### 4.7 Drawdown

$$C_0=0,\quad C_t=\sum_{k=1}^t r_k$$

$$Drawdown=\max_{1\le t\le T}(\max_{0\le k\le t}C_k-C_t)$$

固定本金算术累计收益的最大峰谷差，正数表示回撤幅度。

### 4.8 Margin

$$Margin_{bps}=10000\frac{\sum_tP_t}{\sum_tV_t}$$

总成交额为0时记录 null，不填0或无穷大。

### 4.9 Self-Correlation

对候选 A 与已发布或本轮暂选 B，在 A 的 N 年提交区间按同一交易日历对齐日度 PnL（固定 B 下也可使用归一化 PnL）：

$$\rho_{AB}=\frac{\sum_t(P_{A,t}-\bar P_A)(P_{B,t}-\bar P_B)}{\sqrt{\sum_t(P_{A,t}-\bar P_A)^2\sum_t(P_{B,t}-\bar P_B)^2}}$$

使用 Pearson，不使用累计 PnL、不取绝对值。负相关允许。旧因子原认证年份不限制本次比较。缺失日期、非有限值、零方差不得视为低相关；优先补算，否则标记待处理，不得正式发布。真实已知零敞口与缺失必须区分。跨股票池使用同一市场交易日历；不兼容日历需明确映射标准，V1.0 不静默填充。

### 4.10 Sharpe Improvement

对每个 ρ≥0.70 的对象，重新计算双方在 A 提交区间的 Sharpe。旧 Sharpe>0 时：

$$Improvement=\frac{Sharpe_A-Sharpe_B}{Sharpe_B}$$

要求 Improvement≥0.10，等价于 Sharpe_A≥1.10×Sharpe_B。旧 Sharpe 有限且≤0 时，新因子已通过基础 Sharpe 门槛，允许豁免；不报告无意义的百分比，记录 NONPOSITIVE_BASELINE。旧 Sharpe 无效则待处理。必须对所有高相关对象通过，不能只比较最高相关者。

## 5. 候选池与每100个发布

候选持续提交、回测、基础筛选和历史库预检。单个提交只是候选输入，不直接发布。候选池允许保留超过100个，动态择优；基础失败或历史去重失败记录原因，允许新配置或新窗口重新申请。

每次调度对当前候选快照按 Sharpe 降序、Fitness 降序、N 降序、Turnover 升序、稳定 simulation_id 及提交ID升序排序。先与正式库快照比较，再依序与本轮已暂选对象比较，执行第3节同一规则。不同窗口的比较始终使用当前候选窗口。排序是确定性贪心策略，不保证全局最优，不以相关性连通分组代替两两检测。

暂选不足100个：不发布、不增加正式登记版本，保留候选等待下一轮；达到100个：冻结该轮选择并最终复核，恰好100个唯一新 simulation_id 原子发布。超出部分留待下一轮；每次发布后基于最新正式库重新审核剩余候选，不能沿用旧通过结论。未入选不等于永久淘汰。候选快照冻结后到达的新候选进入下一轮。

每次正式发布只产生一个 release_id 和一份登记清单，序号单调递增，记录100个成员、各自认证区间及指标、数据/引擎/标准版本、审核证据、发布时间。候选状态与正式状态隔离。发布前检查正式库版本未变化；冲突则重审，事务失败整体回滚；重试使用幂等键，禁止重复计数或部分发布。默认发布大小100，改变须升级配置版本并记录，不影响历史发布。

| 发布 | 新增 | 累计（初始为空） |
|---|---:|---:|
| 000001 | 100 | 100 |
| 000002 | 100 | 200 |
| 000003 | 100 | 300 |

```mermaid
flowchart TD
 A[持续提交候选] --> B[全历史回测或缓存]
 B --> C[校验 N 年窗口及基础指标]
 C --> D{达标}
 D -- 否 --> X[记录失败或待补算]
 D -- 是 --> E[正式库相关性预检]
 E --> F{低相关或逐个夏普豁免}
 F -- 否 --> X
 F -- 是 --> G[候选池]
 G --> H[冻结候选及正式库快照]
 H --> I[确定性排序与批内逐个择优]
 I --> J{暂选达到100个}
 J -- 否 --> K[保留候选等待新增]
 K --> G
 J -- 是 --> L[最终复核与版本校验]
 L --> M{全部通过且版本一致}
 M -- 否 --> H
 M -- 是 --> N[原子发布100个并统一登记]
 N --> O[剩余候选基于新库重审]
 O --> G
```

## 6. 大规模相关性计算

先做身份去重及基础绩效预筛；按提交窗口、数据版本和交易日历分组复用旧 PnL。对日期×因子矩阵逐列中心化、除以 L2 范数，相关性为标准化矩阵乘积。使用 Float64 BLAS，候选和历史双向分块（建议初始256×4096，可配置）；遇到确定失败的比较对象可提前终止。不得构建或永久保存全库平方级矩阵。只保存高相关对象、失败原因、最大已检相关性、比较数量及快照版本；提前终止时明确标记未完整扫描，不冒充完整统计。临界阈值使用统一精度复核，不用显示值判定。缺失及零方差先校验。

## 7. 存储与模块边界

以下为逻辑结构，不要求替换现有数据库或服务：

```text
FactorPool/
├── src/factorpool/          # 复用现有研究与报告引擎
├── backend/                 # 候选、审核、发布事务及查询
├── services/worker_service/ # 批量计算任务
├── services/data_service/   # 历史数据与缓存
└── tests/                   # 公式、批次、并发验收
```

| 逻辑实体 | 最少字段 |
|---|---|
| factors | factor_id, source, params, source_hash |
| simulations | simulation_id, factor_id, universe, effective_settings |
| daily | simulation_id, result_version, date, pnl, traded_value, book_size, max_weight, long_count, short_count, validity |
| submissions | submission_id, simulation_id, start_year, end_year, submitted_at, status, reason, standard_version |
| metrics | submission_id, result_version, sharpe, returns, fitness, turnover, max_weight, drawdown, margin_bps |
| correlations | submission_id, peer_simulation_id, window, rho, new_sharpe, peer_sharpe, decision, snapshot_version |
| releases | release_id, published_at, pool_version, count, standard_version, idempotency_key |
| release_members | release_id, submission_id, simulation_id, result_version |

日度数据按 simulation_id、结果版本、年份分区（可用 Parquet）；正式登记采用现有事务型持久层，禁止用多个独立 Parquet 文件模拟原子事务。原始认证证据不可变；后续数据更新独立版本化。

## 8. 开发与验收要求

复用现有 src/factorpool/reporting、simulation、runner 和 native 统计能力；先核对公式与现有实现差异，必要时新增明确的认证统计入口，不静默修改已有研究报表。现有报告会移除部分日度中间序列，认证应在移除前持久化必要字段。股票池提供者、Max Weight、全历史缓存和正式发布能力须实际验证，不因文档存在宣称已实现。

必须覆盖：严格阈值等号、10%豁免等号、负相关、多个高相关对象中一个失败、旧 Sharpe≤0、零方差、缺失日期、真实空仓、跨股票池、旧认证窗口不重叠、自然年完整性、缓存版本、输入顺序置换、分块与直接 Pearson 一致性、99个不发布、100个发布、超过100个剩余重审、重复身份不计数、并发版本冲突、事务回滚及幂等重试。

实现时保持现有架构与接口，先建立单一认证规则源，再接入候选池和发布服务；不得额外引入2N窗口、逐年绩效门槛、子股票池强制检测或永久相关性分组。交付时报告实际修改文件、测试结果、未实现项及与本标准的差异。
