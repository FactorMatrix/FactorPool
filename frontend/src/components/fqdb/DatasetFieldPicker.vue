<script setup>
import { computed, ref, watch } from "vue";

const props = defineProps({
  datasets: { type: Array, required: true },
  selectedFields: { type: Array, required: true },
});
const emit = defineEmits(["add-field", "remove-field", "select-dataset"]);

const selectedDatasetId = ref("");
const fieldQuery = ref("");
const selectedFieldName = ref("");
const basis = ref("");
const offset = ref("");
const growth = ref("");
const alias = ref("");

watch(
  () => props.datasets,
  (list) => {
    if (!selectedDatasetId.value && list.length) {
      selectedDatasetId.value = list[0].dataset_id;
    }
  },
  { immediate: true },
);

watch(selectedDatasetId, (id) => {
  selectedFieldName.value = "";
  basis.value = "";
  offset.value = "";
  growth.value = "";
  alias.value = "";
  emit("select-dataset", id);
});

const currentDataset = computed(() =>
  props.datasets.find((d) => d.dataset_id === selectedDatasetId.value) || null,
);

const filteredFields = computed(() => {
  const fields = currentDataset.value?.fields || [];
  const q = fieldQuery.value.trim().toLowerCase();
  if (!q) return fields;
  return fields.filter(
    (f) =>
      f.name.toLowerCase().includes(q) ||
      (f.description || "").toLowerCase().includes(q),
  );
});

function handleAdd() {
  if (!currentDataset.value || !selectedFieldName.value) return;
  const spec = {
    dataset: currentDataset.value.dataset_id,
    field: selectedFieldName.value,
    basis: basis.value || null,
    offset: offset.value === "" ? null : Number(offset.value),
    growth: growth.value || null,
    alias: alias.value.trim() || null,
  };
  emit("add-field", spec);
  alias.value = "";
}
</script>

<template>
  <section class="fp-card">
    <div class="fp-card-head">
      <h3>1. 数据集与字段配置</h3>
      <span v-if="currentDataset" class="fp-muted">
        覆盖周期：{{ currentDataset.coverage?.available_periods ?? 0 }} /
        {{ currentDataset.coverage?.total_periods ?? 0 }}
      </span>
    </div>

    <div class="fp-grid">
      <label>
        <span>数据集</span>
        <select v-model="selectedDatasetId">
          <option
            v-for="ds in datasets"
            :key="ds.dataset_id"
            :value="ds.dataset_id"
          >
            {{ ds.dataset_id }} ({{ ds.frequency }})
          </option>
        </select>
      </label>

      <label>
        <span>字段筛选</span>
        <input v-model="fieldQuery" placeholder="按名称或说明筛选字段" />
      </label>

      <label>
        <span>字段</span>
        <select v-model="selectedFieldName">
          <option value="">请选择字段</option>
          <option v-for="f in filteredFields" :key="f.name" :value="f.name">
            {{ f.name }} · {{ f.semantics }}
          </option>
        </select>
      </label>

      <label v-if="currentDataset?.is_financial">
        <span>财务口径</span>
        <select v-model="basis">
          <option value="">原始字段</option>
          <option value="lf">_lf (最新财报)</option>
          <option value="mrq">_mrq (单季度)</option>
          <option value="ttm">_ttm (滚动四季)</option>
          <option value="lyr">_lyr (最新年报)</option>
          <option value="ytd">_ytd (年内累计)</option>
        </select>
      </label>

      <label>
        <span>历史偏移 (0 起始)</span>
        <input v-model="offset" type="number" min="0" placeholder="如 0 / 1 / 4" />
      </label>

      <label>
        <span>增长率</span>
        <select v-model="growth">
          <option value="">无</option>
          <option value="yoy">_yoy (同比)</option>
          <option value="qoq">_qoq (环比季)</option>
          <option value="mom">_mom (环比月)</option>
        </select>
      </label>

      <label>
        <span>可选别名</span>
        <input v-model="alias" placeholder="lowercase_snake_case" />
      </label>

      <div class="fp-actions">
        <button
          type="button"
          class="primary"
          :disabled="!selectedFieldName"
          @click="handleAdd"
        >
          添加字段
        </button>
      </div>
    </div>

    <div v-if="selectedFields.length" class="fp-chip-list">
      <span
        v-for="(item, idx) in selectedFields"
        :key="`${item.dataset}-${item.field}-${idx}`"
        class="fp-chip"
      >
        {{ item.dataset }}.{{ item.field
        }}<template v-if="item.basis">_{{ item.basis }}</template
        ><template v-if="item.offset !== null && item.offset !== undefined"
          >_{{ item.offset }}</template
        ><template v-if="item.growth">_{{ item.growth }}</template
        ><template v-if="item.alias"> AS {{ item.alias }}</template>
        <button type="button" @click="emit('remove-field', idx)">×</button>
      </span>
    </div>
  </section>
</template>
