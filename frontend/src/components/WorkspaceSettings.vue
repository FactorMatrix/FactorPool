<script setup>
import { computed, reactive, ref, watch } from "vue";
import UiIcon from "./UiIcon.vue";
import SettingsCapabilities from "./SettingsCapabilities.vue";

const props = defineProps({
  values: Object,
  catalogDatasets: { type: Array, default: () => [] },
  resolved: Object,
  resolveError: String,
  resolving: Boolean,
});
const emit = defineEmits(["apply", "close", "resolve"]);

const clone = (value) => JSON.parse(JSON.stringify(value));

const DEFAULT_SETTINGS = {
  instrument_type: "EQUITY",
  region: "CHN",
  universe: "ALL_A",
  frequency: "1d",
  start_date: "2016-01-01",
  end_date: "2026-01-01",
  delay: 0,
  decay: 0,
  neutralization: "MARKET",
  truncation: 0,
  pasteurization: "ON",
  nan_handling: "OFF",
  test_period: "P0Y0M",
};

const initial = clone(props.values || {});
const draft = reactive({
  settings: { ...DEFAULT_SETTINGS, ...(initial.settings || {}) },
  data: { fields: {}, ...(initial.data || {}) },
  factor: { ...(initial.factor || {}) },
});

const error = ref("");
const universeMode = ref(
  Array.isArray(draft.settings.universe)
    ? "CUSTOM"
    : draft.settings.universe === "fixture"
      ? "fixture"
      : "ALL_A",
);
const customUniverse = ref(
  Array.isArray(draft.settings.universe) ? draft.settings.universe.join(", ") : "",
);

// Dynamic frequency options linked with registered catalog datasets
const frequencyOptions = computed(() => {
  const supported = ["1d", "1m", "5m", "15m", "30m", "60m"];
  const catalogFreqs = new Set(
    (props.catalogDatasets || [])
      .map((ds) => ds.frequency)
      .filter((f) => supported.includes(f)),
  );
  return supported.map((freq) => ({
    value: freq,
    label: freq === "1d" ? "1d · 日频" : `${freq} · 分钟频`,
    available: catalogFreqs.size === 0 || catalogFreqs.has(freq),
  }));
});

// Frequency-aware Delay unit label
const delayUnitLabel = computed(() => {
  const f = draft.settings.frequency || "1d";
  if (f === "1d") return "单位：交易日 (1d bar)";
  return `单位：基础行情 bar (${f})`;
});

// Override detection from resolved script
const overriddenSet = computed(() => new Set(props.resolved?.overridden_fields || []));
const isOverridden = (path) => overriddenSet.value.has(path);

const sourceRows = computed(() => {
  const eff = props.resolved?.effective_config;
  const srcs = props.resolved?.config_sources;
  if (!eff || !srcs) return [];
  const rows = [];
  for (const [k, v] of Object.entries(eff.settings || {})) {
    rows.push({
      path: `settings.${k}`,
      value: typeof v === "object" ? JSON.stringify(v) : String(v),
      source: srcs.settings?.[k] || "default",
    });
  }
  for (const [k, v] of Object.entries(eff.data?.fields || {})) {
    rows.push({
      path: `data.fields.${k}`,
      value: String(v),
      source: srcs.data?.fields?.[k] || "python",
    });
  }
  for (const [k, v] of Object.entries(eff.factor || {})) {
    rows.push({
      path: `factor.${k}`,
      value: typeof v === "object" ? JSON.stringify(v) : String(v),
      source: srcs.factor?.[k] || "python",
    });
  }
  return rows;
});

const sourceBadgeText = (src) =>
  src === "python" ? "Python 覆盖" : src === "workspace" ? "前端 Settings" : "系统默认";

const previewKey = computed(() =>
  JSON.stringify({ draft, universeMode: universeMode.value, customUniverse: customUniverse.value }),
);
const previewRequested = ref(null);
const previewCurrent = computed(() => previewRequested.value === previewKey.value);

watch(
  () => props.values,
  (next) => {
    if (!next) return;
    const c = clone(next);
    Object.assign(draft.settings, DEFAULT_SETTINGS, c.settings || {});
    draft.data = { fields: {}, ...(c.data || {}) };
    draft.factor = { ...(c.factor || {}) };
  },
  { deep: true },
);

function buildConfig() {
  const value = clone(draft);
  if (universeMode.value === "CUSTOM") {
    const syms = customUniverse.value
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    if (!syms.length) throw new Error("自定义标的池至少需要一个证券代码");
    value.settings.universe = syms;
  } else {
    value.settings.universe = universeMode.value;
  }
  if (value.settings.start_date > value.settings.end_date) {
    throw new Error("end_date 不能早于 start_date");
  }
  if (!Number.isInteger(value.settings.delay) || value.settings.delay < 0 || value.settings.delay > 512) {
    throw new Error("delay 必须为 0..512 的整数");
  }
  if (!Number.isInteger(value.settings.decay) || value.settings.decay < 0 || value.settings.decay > 512) {
    throw new Error("decay 必须为 0..512 的整数");
  }
  if (typeof value.settings.truncation !== "number" || value.settings.truncation < 0 || value.settings.truncation > 1) {
    throw new Error("truncation 必须为 0..1 之间的数值");
  }
  return value;
}

function apply() {
  try {
    error.value = "";
    emit("apply", buildConfig());
    emit("close");
  } catch (e) {
    error.value = e.message;
  }
}

function resolve() {
  try {
    error.value = "";
    const value = buildConfig();
    previewRequested.value = previewKey.value;
    emit("resolve", value);
  } catch (e) {
    error.value = e.message;
  }
}
</script>

<template>
  <section class="settings-panel" aria-label="模拟设置" @keydown.esc.stop="emit('close')">
    <div class="settings-title">
      <strong>Simulation Settings</strong>
      <button class="icon-button" aria-label="关闭设置" @click="emit('close')">
        <UiIcon name="close" />
      </button>
    </div>
    <form @submit.prevent="apply">
      <p class="settings-note">
        统一 snake_case 配置（优先级：Python <code>config</code> &gt; 前端 Settings &gt; 系统默认值）。
        聚合周期在 <code>PythonIndicator.__init__</code> 中通过 <code>Consolidator</code> 独立注册。
      </p>

      <div class="settings-grid">
        <label :class="{ overridden: isOverridden('settings.instrument_type') }">
          <span class="field-head">INSTRUMENT_TYPE <em v-if="isOverridden('settings.instrument_type')" class="override-badge">Python 覆盖</em></span>
          <span>资产类型</span>
          <select v-model="draft.settings.instrument_type" aria-label="资产类型">
            <option value="EQUITY">EQUITY · 股票</option>
          </select>
        </label>

        <label :class="{ overridden: isOverridden('settings.region') }">
          <span class="field-head">REGION <em v-if="isOverridden('settings.region')" class="override-badge">Python 覆盖</em></span>
          <span>市场区域</span>
          <select v-model="draft.settings.region" aria-label="市场区域">
            <option value="CHN">CHN · 中国市场</option>
          </select>
        </label>

        <label :class="{ overridden: isOverridden('settings.frequency') }">
          <span class="field-head">FREQUENCY <em v-if="isOverridden('settings.frequency')" class="override-badge">Python 覆盖</em></span>
          <span>基础行情频率</span>
          <select v-model="draft.settings.frequency" aria-label="基础行情频率">
            <option v-for="opt in frequencyOptions" :key="opt.value" :value="opt.value">
              {{ opt.label }}{{ opt.available ? "" : " (未注册数据集)" }}
            </option>
          </select>
        </label>

        <label :class="{ overridden: isOverridden('settings.universe') }">
          <span class="field-head">UNIVERSE <em v-if="isOverridden('settings.universe')" class="override-badge">Python 覆盖</em></span>
          <span>标的池</span>
          <select v-model="universeMode" aria-label="标的池模式">
            <option value="ALL_A">ALL_A · 全市场动态A股</option>
            <option value="CUSTOM">自定义标的列表</option>
            <option value="fixture">fixture · 合成样例</option>
          </select>
        </label>

        <label v-if="universeMode === 'CUSTOM'" class="wide">
          <span class="field-head">SYMBOLS</span>
          <span>自定义证券代码（逗号分隔）</span>
          <input v-model="customUniverse" placeholder="000001.XSHE, 600000.XSHG" aria-label="证券代码" />
        </label>

        <label :class="{ overridden: isOverridden('settings.start_date') }">
          <span class="field-head">START_DATE <em v-if="isOverridden('settings.start_date')" class="override-badge">Python 覆盖</em></span>
          <span>开始日期</span>
          <input v-model="draft.settings.start_date" type="date" aria-label="开始日期" required />
        </label>

        <label :class="{ overridden: isOverridden('settings.end_date') }">
          <span class="field-head">END_DATE <em v-if="isOverridden('settings.end_date')" class="override-badge">Python 覆盖</em></span>
          <span>结束日期</span>
          <input v-model="draft.settings.end_date" type="date" aria-label="结束日期" required />
        </label>

        <label :class="{ overridden: isOverridden('settings.delay') }">
          <span class="field-head">DELAY <em v-if="isOverridden('settings.delay')" class="override-badge">Python 覆盖</em></span>
          <span>信号延迟 · {{ delayUnitLabel }}</span>
          <input v-model.number="draft.settings.delay" type="number" min="0" max="512" aria-label="信号延迟" required />
        </label>

        <label :class="{ overridden: isOverridden('settings.decay') }">
          <span class="field-head">DECAY <em v-if="isOverridden('settings.decay')" class="override-badge">Python 覆盖</em></span>
          <span>因子输出衰减（单位：有效因子发布次数）</span>
          <input v-model.number="draft.settings.decay" type="number" min="0" max="512" aria-label="因子输出衰减" required />
        </label>

        <label :class="{ overridden: isOverridden('settings.neutralization') }">
          <span class="field-head">NEUTRALIZATION <em v-if="isOverridden('settings.neutralization')" class="override-badge">Python 覆盖</em></span>
          <span>中性化</span>
          <select v-model="draft.settings.neutralization" aria-label="中性化">
            <option value="MARKET">MARKET · 市场均值中性化</option>
            <option value="NONE">NONE · 不做中性化</option>
          </select>
        </label>

        <label :class="{ overridden: isOverridden('settings.truncation') }">
          <span class="field-head">TRUNCATION <em v-if="isOverridden('settings.truncation')" class="override-badge">Python 覆盖</em></span>
          <span>单标的权重截断 (0..1)</span>
          <input v-model.number="draft.settings.truncation" type="number" min="0" max="1" step="any" aria-label="单标的权重截断" required />
        </label>

        <label :class="{ overridden: isOverridden('settings.pasteurization') }">
          <span class="field-head">PASTEURIZATION <em v-if="isOverridden('settings.pasteurization')" class="override-badge">Python 覆盖</em></span>
          <span>非标的池成员清洗</span>
          <select v-model="draft.settings.pasteurization" aria-label="非标的池成员清洗">
            <option value="ON">ON · 仅保留标的池内成员</option>
            <option value="OFF">OFF · 保留全部有效证券</option>
          </select>
        </label>

        <label :class="{ overridden: isOverridden('settings.nan_handling') }">
          <span class="field-head">NAN_HANDLING <em v-if="isOverridden('settings.nan_handling')" class="override-badge">Python 覆盖</em></span>
          <span>缺失值处理</span>
          <select v-model="draft.settings.nan_handling" aria-label="缺失值处理">
            <option value="OFF">OFF · 保持 NaN 不填零</option>
          </select>
        </label>

        <label :class="{ overridden: isOverridden('settings.test_period') }">
          <span class="field-head">TEST_PERIOD <em v-if="isOverridden('settings.test_period')" class="override-badge">Python 覆盖</em></span>
          <span>样本外切分时长</span>
          <input v-model="draft.settings.test_period" aria-label="样本外切分时长" placeholder="P0Y0M / P1Y6M" required />
        </label>
      </div>

      <div class="config-preview">
        <button type="button" class="settings-cancel" aria-label="查看生效配置与来源" :disabled="resolving" @click="resolve">
          {{ resolving ? "正在解析…" : "查看生效配置与来源" }}
        </button>
        <p v-if="previewCurrent && resolveError" class="settings-error" role="alert">{{ resolveError }}</p>
        <template v-else-if="previewCurrent && resolved">
          <p class="resolved-header">
            入口类：<strong>{{ resolved.factor_class }}</strong>
            <span v-if="resolved.overridden_fields?.length" class="override-summary">
              · Python 覆盖 {{ resolved.overridden_fields.length }} 项
            </span>
          </p>
          <table v-if="sourceRows.length" class="source-table" aria-label="字段生效来源表">
            <thead>
              <tr><th>字段路径</th><th>生效值</th><th>来源</th></tr>
            </thead>
            <tbody>
              <tr v-for="row in sourceRows" :key="row.path">
                <td class="mono">{{ row.path }}</td>
                <td class="mono">{{ row.value }}</td>
                <td><span class="src-tag" :class="row.source">{{ sourceBadgeText(row.source) }}</span></td>
              </tr>
            </tbody>
          </table>
          <pre aria-label="有效配置">{{ JSON.stringify(resolved.effective_config, null, 2) }}</pre>
        </template>
      </div>

      <SettingsCapabilities />
      <p v-if="error" class="settings-error" role="alert">{{ error }}</p>
      <div class="settings-actions">
        <button type="button" class="settings-cancel" @click="emit('close')">取消</button>
        <button class="apply-button" type="submit">应用设置</button>
      </div>
    </form>
  </section>
</template>

<style scoped>
.settings-grid label { font-size: 11px; }
.settings-grid label > span:not(.field-head) { font-size: 10px; color: #9aa7bd; }
.field-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; font-weight: 600; }
.override-badge {
  font-style: normal;
  font-size: 10px;
  padding: 1px 6px;
  border-radius: 999px;
  background: rgba(245, 158, 11, 0.2);
  color: #fbbf24;
  border: 1px solid rgba(245, 158, 11, 0.45);
}
.settings-grid label.overridden select,
.settings-grid label.overridden input { border-color: #f59e0b; }
.settings-note { color: #bdc7d7; font-size: 12px; line-height: 1.7; margin: 0 0 18px; }
.config-preview { margin-top: 20px; font-size: 12px; }
.config-preview pre {
  max-height: 220px;
  overflow: auto;
  padding: 12px;
  background: #2b2b2b;
  color: #d5dbe4;
  line-height: 1.5;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  margin-top: 10px;
}
.config-preview button { padding: 7px 12px; }
.resolved-header { margin: 10px 0 8px; color: #dbe3f0; }
.override-summary { color: #fbbf24; font-size: 11px; }
.source-table { width: 100%; border-collapse: collapse; font-size: 11px; margin-bottom: 8px; }
.source-table th, .source-table td { border-bottom: 1px solid #3f4656; padding: 5px 6px; text-align: left; }
.source-table .mono { font-family: Consolas, monospace; }
.src-tag { padding: 1px 6px; border-radius: 4px; font-size: 10px; }
.src-tag.python { background: rgba(245, 158, 11, 0.2); color: #fbbf24; }
.src-tag.workspace { background: rgba(59, 130, 246, 0.2); color: #93c5fd; }
.src-tag.default { background: rgba(148, 163, 184, 0.16); color: #cbd5e1; }
</style>
