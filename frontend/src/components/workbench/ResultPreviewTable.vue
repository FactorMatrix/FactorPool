<script setup>
defineProps({
  columns: { type: Array, required: true },
  rows: { type: Array, required: true },
  rowCount: { type: Number, default: 0 },
  busy: { type: Boolean, default: false },
  canExport: { type: Boolean, default: false },
});
const emit = defineEmits(["export"]);
</script>

<template>
  <section class="fp-card">
    <div class="fp-card-head">
      <h3>3. 结果预览与导出</h3>
      <div class="fp-export-bar">
        <span class="fp-muted">共 {{ rowCount }} 行（展示前 {{ rows.length }} 行）</span>
        <button
          v-for="fmt in ['csv', 'parquet', 'xlsx', 'dta']"
          :key="fmt"
          type="button"
          :disabled="busy || !canExport"
          @click="emit('export', fmt)"
        >
          导出 {{ fmt.toUpperCase() }}
        </button>
      </div>
    </div>

    <div v-if="rows.length" class="fp-table-wrap">
      <table>
        <thead>
          <tr>
            <th v-for="col in columns" :key="col">{{ col }}</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="(row, idx) in rows" :key="idx">
            <td v-for="col in columns" :key="col">
              {{ row[col] === null || row[col] === undefined ? "NULL" : row[col] }}
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <p v-else class="fp-muted">尚未生成预览或计算结果。</p>
  </section>
</template>
