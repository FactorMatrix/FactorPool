<script setup>
import { computed, ref } from "vue";
import { api } from "../api";
const catalog = ref(null), error = ref(""), loading = ref(false);
const rows = computed(() => (catalog.value?.fields || []).flatMap((field) =>
  (field.options?.length ? field.options : [{ value: field.legal_values }])
    .map((option) => ({ field, option, status: option.status || field.status }))));
const show = (value) => value === undefined ? "未指定" : typeof value === "string" ? value : JSON.stringify(value);
async function open(event) {
  if (!event.target.open || catalog.value || loading.value) return;
  loading.value = true;
  try { catalog.value = await api("/simulation-settings"); }
  catch (e) { error.value = e.message; }
  finally { loading.value = false; }
}
</script>
<template>
  <details class="config-coverage" @toggle="open">
    <summary>配置能力清单 · 13 项 snake_case Settings</summary>
    <p v-if="loading">正在读取配置能力…</p>
    <p v-else-if="error" role="status">{{ error }}</p>
    <template v-else-if="catalog">
      <p>{{ catalog.description }}</p>
      <div class="coverage-scroll">
        <table aria-label="配置覆盖表">
          <thead><tr><th>参数 / 位置</th><th>选项 / 类型</th><th>默认值</th><th>说明</th></tr></thead>
          <tbody><tr v-for="(row, index) in rows" :key="index">
            <td>{{ row.field.field }}<small>{{ row.field.location }}</small></td>
            <td>{{ show(row.option.value) }}<small>{{ row.field.type }}</small></td>
            <td>{{ show(row.field.project_default) }}</td>
            <td>{{ row.option.meaning || row.field.stage }}</td>
          </tr></tbody>
        </table>
      </div>
    </template>
  </details>
</template>
<style scoped>
.config-coverage { margin-top: 18px; font-size: 12px; }
summary { cursor: pointer; font-weight: 600; }
.coverage-scroll { max-height: 260px; overflow: auto; }
table { border-collapse: collapse; min-width: 600px; width: 100%; }
th, td { border-bottom: 1px solid #3f4656; padding: 7px; text-align: left; vertical-align: top; }
small { display: block; color: #9aa7bd; margin-top: 3px; }
</style>
