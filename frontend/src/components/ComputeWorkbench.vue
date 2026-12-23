<script setup>
import { ref, computed, onMounted, watch } from "vue";
import { api } from "../api";

const datasets = ref([]);
const activeDatasetId = ref("");
const activeDataset = ref(null);
const datasetFields = ref([]);
const fieldSearch = ref("");
const selectedGroup = ref("all");

const instrumentsInput = ref("");
const startDate = ref("2024-01-01");
const endDate = ref("2025-12-31");
const availabilityRule = ref("next_trading_day");
const strictPit = ref(true);

const batchBasis = ref("");
const batchOffset = ref(0);
const batchGrowth = ref("");

const selectedSpecs = ref([]);
const expressions = ref([]);
const exprInput = ref("");
const exprAlias = ref("");

const loading = ref(false);
const validating = ref(false);
const errorBanner = ref("");
const validationInfo = ref(null);
const availabilityReport = ref(null);
const result = ref(null);

const FINANCIAL_BASES = [
  { value: "", label: "原始值 (无后缀)" },
  { value: "lf", label: "_lf (最近可用财报)" },
  { value: "mrq", label: "_mrq (最近单季度)" },
  { value: "ttm", label: "_ttm (滚动十二个月)" },
  { value: "lyr", label: "_lyr (最近完整年报)" },
  { value: "ytd", label: "_ytd (年初至今累计)" },
];

const GROWTH_OPTIONS = [
  { value: "", label: "无增长率" },
  { value: "yoy", label: "_yoy (同比)" },
  { value: "qoq", label: "_qoq (季环比)" },
  { value: "mom", label: "_mom (月环比)" },
];

const fieldGroups = computed(() => {
  const groups = new Map();
  for (const f of datasetFields.value) {
    const key = f.group || "_default";
    const label = f.group_label || (f.group ? f.group : "默认分组");
    if (!groups.has(key)) groups.set(key, label);
  }
  return Array.from(groups.entries()).map(([key, label]) => ({ key, label }));
});

const filteredFields = computed(() => {
  const kw = fieldSearch.value.trim().toLowerCase();
  return datasetFields.value.filter(f => {
    if (selectedGroup.value !== "all" && (f.group || "_default") !== selectedGroup.value) return false;
    if (!kw) return true;
    return (
      f.name.toLowerCase().includes(kw) ||
      (f.description || "").toLowerCase().includes(kw)
    );
  });
});

function isBasisAllowed(field, basis) {
  if (!basis) return true;
  if (!activeDataset.value?.is_financial_statement) return false;
  if (["non_numeric_or_event", "unknown", "ratio_or_per_share"].includes(field.semantics)) return false;
  if (basis === "ytd" && field.semantics === "point_stock") return false;
  return true;
}

function isGrowthAllowed(field, basis, growth) {
  if (!growth) return true;
  if (["non_numeric_or_event", "unknown"].includes(field.semantics)) return false;
  if (growth === "qoq") {
    if (["lf", "ytd"].includes(basis) && field.semantics === "cumulative_flow") return false;
    if (basis === "lyr") return false;
  }
  if (growth === "mom") {
    if (basis || !["1M", "1mo", "monthly", "month"].includes(activeDataset.value?.frequency || "")) return false;
  }
  return true;
}

function canonicalPreview(spec) {
  if (spec.alias) return spec.alias;
  if (!spec.basis && spec.offset === null && !spec.growth) return spec.field;
  const parts = [spec.field];
  if (spec.basis) parts.push(spec.basis);
  parts.push(String(spec.offset ?? 0));
  if (spec.growth) parts.push(spec.growth);
  return parts.join("_");
}

function formulaPreview(spec) {
  if (!spec.basis && spec.offset === null && !spec.growth) return `${spec.dataset}.${spec.field}`;
  const base = spec.basis
    ? `${spec.basis}(${spec.field}, ${spec.offset ?? 0})`
    : `lag(${spec.field}, ${spec.offset ?? 0})`;
  return spec.growth ? `${spec.growth}(${base})` : base;
}

async function loadDatasets() {
  errorBanner.value = "";
  try {
    const data = await api("/fqdb/datasets");
    datasets.value = data.datasets || [];
    if (datasets.value.length && !activeDatasetId.value) {
      activeDatasetId.value = datasets.value[0].dataset_id;
    }
  } catch (err) {
    errorBanner.value = err.message || "无法加载 FQDB 数据集目录";
  }
}

async function loadFields(datasetId) {
  if (!datasetId) return;
  errorBanner.value = "";
  selectedGroup.value = "all";
  try {
    const data = await api(`/fqdb/datasets/${encodeURIComponent(datasetId)}/fields`);
    activeDataset.value = data.dataset;
    datasetFields.value = data.fields || [];
    if (!data.dataset?.is_financial_statement) batchBasis.value = "";
  } catch (err) {
    errorBanner.value = err.message || "无法加载数据集字段";
  }
}

watch(activeDatasetId, id => {
  if (id) loadFields(id);
});

function addField(field) {
  const basis = batchBasis.value || null;
  const growth = batchGrowth.value || null;
  const offset = basis || growth || Number(batchOffset.value) > 0 ? Number(batchOffset.value) : null;
  selectedSpecs.value.push({
    dataset: activeDatasetId.value,
    field: field.name,
    basis,
    offset,
    growth,
    alias: null,
    semantics: field.semantics,
  });
}

function removeSpec(index) {
  selectedSpecs.value.splice(index, 1);
}

function addExpression() {
  if (!exprInput.value.trim() || !exprAlias.value.trim()) {
    errorBanner.value = "请同时填写算术表达式和显式别名";
    return;
  }
  expressions.value.push({
    expression: exprInput.value.trim(),
    alias: exprAlias.value.trim(),
  });
  exprInput.value = "";
  exprAlias.value = "";
}

function removeExpression(index) {
  expressions.value.splice(index, 1);
}

function buildPayload() {
  const insts = instrumentsInput.value
    .split(/[,\s]+/)
    .map(s => s.trim())
    .filter(Boolean);
  return {
    primary_dataset: activeDatasetId.value,
    fields: selectedSpecs.value.map(s => ({
      dataset: s.dataset,
      field: s.field,
      basis: s.basis || null,
      offset: s.offset,
      growth: s.growth || null,
      alias: s.alias ? s.alias.trim() : null,
    })),
    expressions: expressions.value.map(e => ({ expression: e.expression, alias: e.alias })),
    instruments: insts.length ? insts : null,
    start_date: startDate.value || null,
    end_date: endDate.value || null,
    availability_rule: availabilityRule.value,
    strict_pit: strictPit.value,
    preview_limit: 100,
  };
}

async function checkAvailability() {
  if (!activeDatasetId.value) return;
  errorBanner.value = "";
  try {
    const qs = new URLSearchParams({
      dataset: activeDatasetId.value,
      ...(startDate.value ? { start_date: startDate.value } : {}),
      ...(endDate.value ? { end_date: endDate.value } : {}),
    });
    availabilityReport.value = await api(`/fqdb/availability?${qs.toString()}`);
  } catch (err) {
    errorBanner.value = err.message || "覆盖检查失败";
  }
}

async function validateConfig() {
  validating.value = true;
  errorBanner.value = "";
  validationInfo.value = null;
  try {
    validationInfo.value = await api("/fqdb/compute/validate", buildPayload());
  } catch (err) {
    errorBanner.value = err.message || "配置校验未通过";
  } finally {
    validating.value = false;
  }
}

async function executeCompute() {
  loading.value = true;
  errorBanner.value = "";
  try {
    result.value = await api("/fqdb/compute/execute", buildPayload());
  } catch (err) {
    errorBanner.value = err.message || "执行计算失败";
  } finally {
    loading.value = false;
  }
}

async function exportFile(format) {
  errorBanner.value = "";
  try {
    const response = await fetch("/api/fqdb/compute/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...buildPayload(), format }),
    });
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new Error(data.error || `导出失败 ${response.status}`);
    }
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `factorpool_compute.${format}`;
    link.click();
    URL.revokeObjectURL(url);
  } catch (err) {
    errorBanner.value = err.message || "导出失败";
  }
}

onMounted(loadDatasets);
</script>

<template>
  <div class="fqdb-workbench">
    <header class="fqdb-bar">
      <div class="fqdb-controls">
        <label>
          数据集
          <select v-model="activeDatasetId">
            <option v-for="ds in datasets" :key="ds.dataset_id" :value="ds.dataset_id">
              {{ ds.dataset_id }} · {{ ds.name }}
            </option>
          </select>
        </label>
        <label>
          标的（逗号分隔）
          <input v-model="instrumentsInput" placeholder="留空表示全部，例如 000001.SZ" />
        </label>
        <label>
          开始日期
          <input v-model="startDate" type="date" />
        </label>
        <label>
          结束日期
          <input v-model="endDate" type="date" />
        </label>
        <label>
          PIT 生效规则
          <select v-model="availabilityRule">
            <option value="next_trading_day">下一交易日可用</option>
            <option value="same_day">公告当日可用</option>
          </select>
        </label>
      </div>
      <div class="fqdb-actions">
        <button @click="checkAvailability">检查覆盖</button>
        <button :disabled="validating" @click="validateConfig">校验配置</button>
        <button class="active" :disabled="loading" @click="executeCompute">
          {{ loading ? "计算中..." : "执行预览" }}
        </button>
      </div>
    </header>

    <div v-if="errorBanner" class="fqdb-error">{{ errorBanner }}</div>
    <div v-if="validationInfo?.valid" class="fqdb-ok">
      配置校验通过：已确认 {{ validationInfo.fields.length }} 个字段、{{ validationInfo.expressions.length }} 个表达式。
    </div>
    <div v-if="availabilityReport" class="fqdb-info">
      覆盖区间：{{ availabilityReport.provided_range.start_date || "-" }} ~ {{ availabilityReport.provided_range.end_date || "-" }}
      ｜本地可用包：{{ availabilityReport.available_packages.length }}
      ｜缺失包：{{ availabilityReport.missing_packages.length }}
      ｜声明空期间：{{ availabilityReport.declared_empty_periods.length }}
    </div>

    <div class="fqdb-grid">
      <section class="fqdb-panel">
        <h3>1. 数据集字段与口径</h3>
        <div class="fqdb-filters">
          <input v-model="fieldSearch" placeholder="搜索字段名或中文描述..." />
          <select v-model="selectedGroup">
            <option value="all">全部分组</option>
            <option v-for="g in fieldGroups" :key="g.key" :value="g.key">{{ g.label }}</option>
          </select>
        </div>
        <div class="fqdb-filters">
          <select v-model="batchBasis" :disabled="!activeDataset?.is_financial_statement">
            <option v-for="b in FINANCIAL_BASES" :key="b.value" :value="b.value">{{ b.label }}</option>
          </select>
          <label class="inline-label">
            偏移 n
            <input v-model.number="batchOffset" type="number" min="0" step="1" style="width: 58px" />
          </label>
          <select v-model="batchGrowth">
            <option v-for="g in GROWTH_OPTIONS" :key="g.value" :value="g.value">{{ g.label }}</option>
          </select>
        </div>
        <div class="fqdb-field-list">
          <div v-for="f in filteredFields" :key="f.name" class="fqdb-field-row">
            <div>
              <strong>{{ f.name }}</strong>
              <span class="muted"> · {{ f.description || f.type }}</span>
              <span class="tag">{{ f.semantics }}</span>
            </div>
            <button
              :disabled="!isBasisAllowed(f, batchBasis) || !isGrowthAllowed(f, batchBasis, batchGrowth)"
              @click="addField(f)"
            >
              添加
            </button>
          </div>
        </div>
      </section>

      <section class="fqdb-panel">
        <h3>2. 已选字段与四则运算</h3>
        <table class="fqdb-table" v-if="selectedSpecs.length">
          <thead>
            <tr>
              <th>计算表达式</th>
              <th>标准输出字段名</th>
              <th>自定义别名</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(s, idx) in selectedSpecs" :key="idx">
              <td><code>{{ formulaPreview(s) }}</code></td>
              <td><code>{{ canonicalPreview(s) }}</code></td>
              <td><input v-model="s.alias" placeholder="可选 snake_case" /></td>
              <td><button @click="removeSpec(idx)">移除</button></td>
            </tr>
          </tbody>
        </table>
        <p v-else class="muted">从左侧添加原始或口径计算字段。</p>

        <div class="fqdb-expr-bar">
          <input v-model="exprInput" placeholder="四则运算，例如 net_profit_ttm_0 / operating_revenue_ttm_0" />
          <input v-model="exprAlias" placeholder="别名，例如 net_margin" style="max-width: 160px" />
          <button @click="addExpression">添加表达式</button>
        </div>
        <ul v-if="expressions.length" class="fqdb-expr-list">
          <li v-for="(e, idx) in expressions" :key="idx">
            <code>{{ e.expression }} AS {{ e.alias }}</code>
            <button @click="removeExpression(idx)">移除</button>
          </li>
        </ul>

        <div class="fqdb-export-bar">
          <span>导出结果：</span>
          <button @click="exportFile('csv')">CSV</button>
          <button @click="exportFile('parquet')">Parquet</button>
          <button @click="exportFile('xlsx')">Excel (.xlsx)</button>
          <button @click="exportFile('dta')">Stata (.dta)</button>
        </div>
      </section>
    </div>

    <section v-if="result" class="fqdb-panel fqdb-preview">
      <h3>3. 计算结果预览（共 {{ result.row_count }} 行，展示前 {{ result.preview.length }} 行）</h3>
      <div class="fqdb-null-summary">
        <span v-for="(stat, col) in result.null_stats" :key="col" class="tag">
          {{ col }}: NULL {{ stat.null_count }}/{{ result.row_count }}
        </span>
      </div>
      <div class="fqdb-table-wrap">
        <table class="fqdb-table">
          <thead>
            <tr>
              <th v-for="col in result.columns" :key="col">{{ col }}</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(row, idx) in result.preview" :key="idx">
              <td v-for="col in result.columns" :key="col">
                {{ row[col] === null || row[col] === undefined ? "NULL" : row[col] }}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  </div>
</template>

<style scoped>
.fqdb-workbench {
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.fqdb-bar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 8px;
  padding: 10px 12px;
  background: #fff;
  border: 1px solid #cbd1da;
}
.fqdb-controls,
.fqdb-actions,
.fqdb-filters,
.fqdb-expr-bar,
.fqdb-export-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}
.fqdb-controls label {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}
.fqdb-grid {
  display: grid;
  grid-template-columns: 1fr 1.2fr;
  gap: 12px;
}
.fqdb-panel {
  background: #fff;
  border: 1px solid #cbd1da;
  padding: 10px 12px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.fqdb-panel h3 {
  margin: 0;
  font-size: 13px;
}
.fqdb-field-list {
  max-height: 360px;
  overflow-y: auto;
  border-top: 1px solid #e6e9ef;
}
.fqdb-field-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 6px 0;
  border-bottom: 1px solid #f0f2f5;
}
.fqdb-table-wrap {
  overflow-x: auto;
}
.fqdb-table {
  width: 100%;
  border-collapse: collapse;
}
.fqdb-table th,
.fqdb-table td {
  border: 1px solid #e2e6ec;
  padding: 5px 8px;
  text-align: left;
}
.fqdb-error {
  padding: 8px 10px;
  border: 1px solid #e0a0a0;
  background: #fff3f3;
  color: #a12626;
}
.fqdb-ok {
  padding: 8px 10px;
  border: 1px solid #9fd492;
  background: #f2fbf0;
  color: #2c6e1f;
}
.fqdb-info {
  padding: 8px 10px;
  border: 1px solid #b9d7e0;
  background: #f2f9fb;
  color: #156275;
}
.fqdb-null-summary {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.fqdb-expr-list {
  list-style: none;
  padding: 0;
  margin: 0;
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.fqdb-expr-list li {
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.tag {
  display: inline-block;
  margin-left: 6px;
  padding: 1px 5px;
  background: #eef1f5;
  border-radius: 2px;
  color: #5b6575;
  font-size: 11px;
}
.muted {
  color: #7c8594;
}
</style>
