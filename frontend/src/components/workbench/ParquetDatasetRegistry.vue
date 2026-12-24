<script setup>
import { ref } from "vue";

const props = defineProps({
  busy: { type: Boolean, default: false },
});
const emit = defineEmits(["register"]);

const open = ref(false);
const datasetId = ref("");
const pathText = ref("");
const frequency = ref("1d");
const market = ref("custom");
const asset = ref("generic");
const instrumentColumn = ref("");
const timeColumn = ref("");
const dateEncoding = ref("");
const isFinancial = ref(false);
const semanticsText = ref("");

function parseSemantics(raw) {
  const result = {};
  for (const line of raw.split(/[\n,;]+/)) {
    const trimmed = line.trim();
    if (!trimmed || !trimmed.includes("=")) continue;
    const [k, v] = trimmed.split("=", 2).map((s) => s.trim());
    if (k && v) result[k] = v;
  }
  return result;
}

function submit() {
  if (!datasetId.value.trim() || !pathText.value.trim()) return;
  const rawPaths = pathText.value
    .split(/\n+/)
    .map((s) => s.trim())
    .filter(Boolean);
  const payload = {
    dataset_id: datasetId.value.trim(),
    path: rawPaths.length > 1 ? rawPaths : rawPaths[0],
    frequency: frequency.value,
    market: market.value.trim() || "custom",
    asset: asset.value.trim() || "generic",
    is_financial: isFinancial.value,
    field_semantics: parseSemantics(semanticsText.value),
  };
  if (instrumentColumn.value.trim() !== "") {
    payload.instrument_column = instrumentColumn.value.trim() === "NONE" ? null : instrumentColumn.value.trim();
  }
  if (timeColumn.value.trim() !== "") {
    payload.time_column = timeColumn.value.trim() === "NONE" ? null : timeColumn.value.trim();
  }
  if (dateEncoding.value) {
    payload.date_encoding = dateEncoding.value;
  }
  emit("register", payload);
}
</script>

<template>
  <section class="fp-card">
    <div class="fp-card-head">
      <h3>自定义 Parquet 数据集注册</h3>
      <button type="button" @click="open = !open">
        {{ open ? "收起" : "注册本地 Parquet" }}
      </button>
    </div>

    <div v-if="open" class="fp-grid">
      <label>
        <span>数据集 ID</span>
        <input v-model="datasetId" placeholder="如 custom/stock/bars/1d 或 macro/cpi" />
      </label>

      <label class="fp-span-2">
        <span>Parquet 路径（单文件、目录或多行文件列表）</span>
        <textarea
          v-model="pathText"
          rows="2"
          placeholder="/data/bars.parquet 或 /data/partitioned_bars/"
        />
      </label>

      <label>
        <span>频率</span>
        <select v-model="frequency">
          <option value="1d">1d (日频)</option>
          <option value="1m">1m (分钟)</option>
          <option value="5m">5m</option>
          <option value="1w">1w</option>
          <option value="1M">1M (月频)</option>
          <option value="1Q">1Q (季频)</option>
          <option value="static">static (静态/事件)</option>
        </select>
      </label>

      <label>
        <span>市场</span>
        <input v-model="market" placeholder="cn / us / global / custom" />
      </label>

      <label>
        <span>资产类型</span>
        <input v-model="asset" placeholder="stock / futures / macro / generic" />
      </label>

      <label>
        <span>标的列（留空自动识别，填 NONE 强制为空）</span>
        <input v-model="instrumentColumn" placeholder="instrument / symbol / NONE" />
      </label>

      <label>
        <span>时间列（留空自动识别，填 NONE 强制为空）</span>
        <input v-model="timeColumn" placeholder="trading_date / date / NONE" />
      </label>

      <label>
        <span>日期编码（可选）</span>
        <select v-model="dateEncoding">
          <option value="">自动识别（date / timestamp / ISO 字符串）</option>
          <option value="yyyymmdd">yyyymmdd（整型 YYYYMMDD）</option>
          <option value="non_iso">non_iso（非 ISO 日期字符串）</option>
        </select>
      </label>

      <label>
        <span>显式字段语义（field=semantics，逗号分隔）</span>
        <input v-model="semanticsText" placeholder="revenue=cumulative_flow, total_assets=point_stock" />
      </label>

      <label style="flex-direction: row; align-items: center; gap: 0.4rem;">
        <input v-model="isFinancial" type="checkbox" />
        <span>财务报表数据集（启用 PIT 与财务口径）</span>
      </label>

      <div class="fp-actions">
        <button
          type="button"
          class="primary"
          :disabled="busy || !datasetId.trim() || !pathText.trim()"
          @click="submit"
        >
          注册数据集
        </button>
      </div>
    </div>
  </section>
</template>
