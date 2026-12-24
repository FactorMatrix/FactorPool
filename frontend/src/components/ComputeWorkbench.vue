<script setup>
import { computed, onMounted, ref } from "vue";
import { api } from "../api";
import DatasetFieldPicker from "./workbench/DatasetFieldPicker.vue";
import ExpressionBuilder from "./workbench/ExpressionBuilder.vue";
import ParquetDatasetRegistry from "./workbench/ParquetDatasetRegistry.vue";
import ResultPreviewTable from "./workbench/ResultPreviewTable.vue";

const datasets = ref([]);
const activeDatasetId = ref("");
const selectedFields = ref([]);
const expressions = ref([]);
const instrumentsText = ref("");
const startDate = ref("2024-01-01");
const endDate = ref("2024-12-31");
const asOfDate = ref("");
const busy = ref(false);
const errorText = ref("");
const resultColumns = ref([]);
const resultRows = ref([]);
const totalRows = ref(0);

const parsedInstruments = computed(() =>
  instrumentsText.value
    .split(/[\s,;]+/)
    .map((s) => s.trim())
    .filter(Boolean),
);

function buildComputePayload() {
  return {
    fields: selectedFields.value,
    expressions: expressions.value,
    instruments: parsedInstruments.value.length ? parsedInstruments.value : null,
    start_date: startDate.value || null,
    end_date: endDate.value || null,
    as_of_date: asOfDate.value || null,
    limit: 200,
  };
}

async function loadCatalog() {
  busy.value = true;
  errorText.value = "";
  try {
    const res = await api("/data/catalog");
    datasets.value = res.datasets || [];
  } catch (err) {
    errorText.value = err.message || "加载数据目录失败";
  } finally {
    busy.value = false;
  }
}

async function registerParquetDataset(payload) {
  busy.value = true;
  errorText.value = "";
  try {
    await api("/data/register", payload);
    await loadCatalog();
    activeDatasetId.value = payload.dataset_id;
  } catch (err) {
    errorText.value = err.message || "注册自定义 Parquet 数据集失败";
  } finally {
    busy.value = false;
  }
}

async function unregisterParquetDataset(datasetId) {
  busy.value = true;
  errorText.value = "";
  try {
    await api("/data/unregister", { dataset_id: datasetId });
    await loadCatalog();
  } catch (err) {
    errorText.value = err.message || "移除数据集失败";
  } finally {
    busy.value = false;
  }
}

async function previewRaw() {
  if (!activeDatasetId.value) return;
  busy.value = true;
  errorText.value = "";
  try {
    const res = await api("/data/preview", {
      dataset: activeDatasetId.value,
      instruments: parsedInstruments.value.length ? parsedInstruments.value : null,
      start_date: startDate.value || null,
      end_date: endDate.value || null,
      limit: 100,
    });
    resultColumns.value = res.columns || [];
    resultRows.value = res.rows || [];
    totalRows.value = res.row_count || 0;
  } catch (err) {
    errorText.value = err.message || "原始数据预览失败";
  } finally {
    busy.value = false;
  }
}

async function runCompute() {
  if (!selectedFields.value.length) return;
  busy.value = true;
  errorText.value = "";
  try {
    const res = await api("/data/compute", buildComputePayload());
    resultColumns.value = (res.columns || []).map((c) => c.name);
    resultRows.value = res.rows || [];
    totalRows.value = res.row_count || 0;
  } catch (err) {
    errorText.value = err.message || "计算执行失败";
  } finally {
    busy.value = false;
  }
}

async function exportFile(format) {
  if (!selectedFields.value.length) return;
  busy.value = true;
  errorText.value = "";
  try {
    const response = await fetch("/api/data/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...buildComputePayload(), format }),
    });
    if (!response.ok) {
      let msg = `导出失败 ${response.status}`;
      try {
        const body = await response.json();
        msg = body.error || body.message || msg;
      } catch {
        /* ignore non-JSON error body */
      }
      throw new Error(msg);
    }
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `factorpool_export.${format}`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (err) {
    errorText.value = err.message || "文件导出失败";
  } finally {
    busy.value = false;
  }
}

onMounted(loadCatalog);
</script>

<template>
  <div class="fp-workbench">
    <div class="page-title">
      <div>
        <span class="eyebrow">DATA &amp; COMPUTE WORKBENCH</span>
        <h1>数据与计算工作台</h1>
      </div>
      <div class="fp-top-actions">
        <button type="button" :disabled="busy" @click="loadCatalog">刷新目录</button>
        <button
          type="button"
          :disabled="busy || !activeDatasetId"
          @click="previewRaw"
        >
          原始预览
        </button>
        <button
          type="button"
          class="primary"
          :disabled="busy || !selectedFields.length"
          @click="runCompute"
        >
          执行计算
        </button>
      </div>
    </div>

    <div v-if="errorText" class="error" role="alert">
      {{ errorText }}<button type="button" @click="errorText = ''">关闭</button>
    </div>

    <ParquetDatasetRegistry :busy="busy" @register="registerParquetDataset" />

    <section class="fp-card fp-query-bar">
      <label>
        <span>标的列表（逗号/空格分隔，宏观或静态数据可留空）</span>
        <input v-model="instrumentsText" placeholder="例如: 000001.XSHE, 600519.XSHG" />
      </label>
      <label>
        <span>开始日期</span>
        <input v-model="startDate" type="date" />
      </label>
      <label>
        <span>结束日期</span>
        <input v-model="endDate" type="date" />
      </label>
      <label>
        <span>PIT 观察日（可选）</span>
        <input v-model="asOfDate" type="date" />
      </label>
    </section>

    <DatasetFieldPicker
      :datasets="datasets"
      :selected-fields="selectedFields"
      @select-dataset="activeDatasetId = $event"
      @add-field="selectedFields.push($event)"
      @remove-field="selectedFields.splice($event, 1)"
      @unregister-dataset="unregisterParquetDataset"
    />

    <ExpressionBuilder
      :expressions="expressions"
      @add-expression="expressions.push($event)"
      @remove-expression="expressions.splice($event, 1)"
    />

    <ResultPreviewTable
      :columns="resultColumns"
      :rows="resultRows"
      :row-count="totalRows"
      :busy="busy"
      :can-export="selectedFields.length > 0"
      @export="exportFile"
    />
  </div>
</template>

<style scoped>
.fp-workbench { display: flex; flex-direction: column; gap: 1rem; }
.fp-top-actions, .fp-export-bar, .fp-actions, .fp-meta-badges { display: flex; gap: 0.5rem; align-items: center; flex-wrap: wrap; }
.fp-card { border: 1px solid var(--border, #2b313a); border-radius: 8px; padding: 1rem; background: var(--surface, transparent); }
.fp-card-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.75rem; gap: 0.5rem; flex-wrap: wrap; }
.fp-card-head h3 { margin: 0; font-size: 0.95rem; }
.fp-grid, .fp-query-bar { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 0.75rem; align-items: end; }
.fp-grid label, .fp-query-bar label { display: flex; flex-direction: column; gap: 0.3rem; font-size: 0.85rem; }
.fp-span-2 { grid-column: span 2; }
.fp-badge { padding: 0.15rem 0.45rem; border-radius: 4px; font-size: 0.75rem; border: 1px solid var(--border, #3a424e); }
.fp-badge.ok { border-color: #2e7d32; color: #4caf50; }
.fp-badge.warn { border-color: #c62828; color: #ef5350; }
.fp-link-btn { border: none; background: transparent; color: #ef5350; cursor: pointer; font-size: 0.8rem; text-decoration: underline; }
.fp-chip-list { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 0.75rem; }
.fp-chip { display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.25rem 0.6rem; border-radius: 999px; border: 1px solid var(--border, #3a424e); font-size: 0.82rem; }
.fp-chip button { border: none; background: transparent; cursor: pointer; padding: 0 0.2rem; }
.fp-table-wrap { overflow-x: auto; max-height: 420px; }
.fp-muted { opacity: 0.72; font-size: 0.85rem; }
</style>
