<script setup>
import { ref } from "vue";

defineProps({
  expressions: { type: Array, required: true },
});
const emit = defineEmits(["add-expression", "remove-expression"]);

const exprText = ref("");
const aliasText = ref("");

function handleAdd() {
  const expression = exprText.value.trim();
  const alias = aliasText.value.trim();
  if (!expression || !alias) return;
  emit("add-expression", { expression, alias });
  exprText.value = "";
  aliasText.value = "";
}
</script>

<template>
  <section class="fp-card">
    <div class="fp-card-head">
      <h3>2. 派生四则运算表达式</h3>
      <span class="fp-muted">仅允许 + - * / 与括号，须指定小写 snake_case 别名</span>
    </div>

    <div class="fp-grid">
      <label class="fp-span-2">
        <span>表达式</span>
        <input
          v-model="exprText"
          placeholder="例如: net_profit_ttm_0 / operating_revenue_ttm_0"
        />
      </label>
      <label>
        <span>输出别名</span>
        <input v-model="aliasText" placeholder="例如: net_margin" />
      </label>
      <div class="fp-actions">
        <button
          type="button"
          :disabled="!exprText.trim() || !aliasText.trim()"
          @click="handleAdd"
        >
          添加表达式
        </button>
      </div>
    </div>

    <div v-if="expressions.length" class="fp-chip-list">
      <span
        v-for="(item, idx) in expressions"
        :key="`${item.alias}-${idx}`"
        class="fp-chip"
      >
        {{ item.alias }} = {{ item.expression }}
        <button type="button" @click="emit('remove-expression', idx)">×</button>
      </span>
    </div>
  </section>
</template>
