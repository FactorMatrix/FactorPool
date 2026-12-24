<script setup>
import { onMounted, onBeforeUnmount, watch, ref } from "vue";
import { EditorView, basicSetup } from "codemirror";
import { python, globalCompletion, localCompletionSource } from "@codemirror/lang-python";
import { autocompletion } from "@codemirror/autocomplete";
import { darculaTheme } from "../editorTheme";

const props = defineProps({
  modelValue: String,
  operators: { type: Array, default: () => [] },
  catalogDatasets: { type: Array, default: () => [] },
  resolveError: { type: String, default: "" },
});
const emit = defineEmits(["update:modelValue"]);
const host = ref(null);
let view;

const CONFIG_SETTING_KEYS = [
  ["instrument_type", "资产类型 (EQUITY)"],
  ["region", "市场区域 (CHN)"],
  ["universe", "标的池 (ALL_A 或代码列表)"],
  ["frequency", "基础行情频率 (1d/1m/5m/15m/30m/60m)"],
  ["start_date", "开始日期 (YYYY-MM-DD)"],
  ["end_date", "结束日期 (YYYY-MM-DD)"],
  ["delay", "信号延迟（基础 frequency bar 数）"],
  ["decay", "因子衰减（有效发布次数）"],
  ["neutralization", "中性化 (MARKET / NONE)"],
  ["truncation", "单标的权重上限 (0..1)"],
  ["pasteurization", "标的池清洗 (ON / OFF)"],
  ["nan_handling", "缺失值处理 (OFF)"],
  ["test_period", "样本外切分 (P0Y0M / P1Y6M)"],
];

const DEFAULT_DATASET_FIELDS = [
  "cn/stock/base/1d/open",
  "cn/stock/base/1d/high",
  "cn/stock/base/1d/low",
  "cn/stock/base/1d/close",
  "cn/stock/base/1d/volume",
  "cn/stock/base/1d/amount",
  "cn/stock/base/1m/open",
  "cn/stock/base/1m/high",
  "cn/stock/base/1m/low",
  "cn/stock/base/1m/close",
  "cn/stock/base/1m/volume",
  "cn/stock/base/1m/amount",
];

function extractConfiguredAliases(docText) {
  const aliases = new Set(["time", "end_time", "open", "high", "low", "close", "volume", "amount"]);
  const fieldsBlock = docText.match(/["']fields["']\s*:\s*\{([\s\S]*?)\}/);
  if (fieldsBlock) {
    for (const m of fieldsBlock[1].matchAll(/["']([A-Za-z_]\w*)["']\s*:/g)) {
      aliases.add(m[1]);
    }
  }
  return [...aliases];
}

function catalogFieldRefs() {
  const refs = new Set(DEFAULT_DATASET_FIELDS);
  for (const ds of props.catalogDatasets || []) {
    const id = ds.dataset_id || ds.id;
    if (!id) continue;
    for (const f of ds.fields || []) {
      const name = typeof f === "string" ? f : f.name;
      if (name) refs.add(`${id}/${name}`);
    }
  }
  return [...refs];
}

function factorPoolCompletion(context) {
  const docText = context.state.doc.toString();

  // 1. String literal completion for registered dataset_id/field references & config keys
  const quoted = context.matchBefore(/["'][A-Za-z0-9_\/-]*$/);
  if (quoted) {
    const quoteChar = quoted.text[0];
    const inner = quoted.text.slice(1);
    const options = [];
    for (const [k, detail] of [
      ["settings", "统一配置组 · settings"],
      ["data", "统一配置组 · data"],
      ["factor", "统一配置组 · factor"],
      ["fields", "数据字段映射 · data.fields"],
      ...CONFIG_SETTING_KEYS.map(([k, d]) => [k, `settings.${k} · ${d}`]),
    ]) {
      if (k.startsWith(inner)) {
        options.push({ label: k, type: "property", detail, apply: `${quoteChar}${k}${quoteChar}` });
      }
    }
    for (const refStr of catalogFieldRefs()) {
      if (refStr.includes(inner)) {
        options.push({
          label: refStr,
          type: "variable",
          detail: "已注册数据集字段",
          apply: `${quoteChar}${refStr}${quoteChar}`,
        });
      }
    }
    if (options.length) {
      return { from: quoted.from, options };
    }
  }

  // 2. input.<alias> completion (dynamically synced with config.data.fields)
  const input = context.matchBefore(/\binput(?:\.[A-Za-z_]\w*)?\.?/);
  if (input && (context.explicit || input.text.includes("."))) {
    const fields = extractConfiguredAliases(docText);
    return {
      from: input.from,
      options: fields
        .map((field) => ({
          label: `input.${field}`,
          type: "property",
          detail: field === "time" || field === "end_time" ? "Bar 时间戳 (datetime)" : "数据映射字段 (config.data.fields)",
          apply: `input.${field}`,
        }))
        .filter((item) => item.label.startsWith(input.text)),
    };
  }

  // 3. self.<operator / lifecycle / consolidator> completion
  const token = context.matchBefore(/\bself(?:\.[A-Za-z_]\w*){0,2}\.?/);
  if (token && (context.explicit || token.text.includes("."))) {
    const methods = new Map();
    for (const operator of props.operators) {
      for (const syntax of [operator.frontend, operator.reference?.advanced_syntax]) {
        for (const match of (syntax || "").matchAll(/self\.((?:(?:ts|cs|vc|gp|tf)\.)?[A-Za-z_]\w*)\(/g)) {
          const label = `self.${match[1]}`;
          methods.set(label, {
            label,
            type: "function",
            detail: "Pool 算子 · " + operator.summary,
            apply: label + "(",
          });
          const domain = match[1].split(".");
          if (domain.length === 2) {
            methods.set(`self.${domain[0]}`, {
              label: `self.${domain[0]}`,
              type: "namespace",
              apply: `self.${domain[0]}.`,
            });
          }
        }
      }
    }
    for (const [name, detail] of [
      ["value", "本次输出因子值"],
      ["is_ready", "Indicator 就绪状态（不因返回 False 重置）"],
      ["samples", "累计输入样本数"],
      ["warm_up_period", "预热周期声明"],
      ["current", "当前 IndicatorDataPoint"],
      ["previous", "上次 IndicatorDataPoint"],
    ]) {
      methods.set(`self.${name}`, {
        label: `self.${name}`,
        type: "property",
        detail: "PythonIndicator · " + detail,
        apply: `self.${name}`,
      });
    }
    for (const [name, detail] of [
      ["register_consolidator", "注册独立 Consolidator (consolidator, handler)"],
      ["update", "更新回调（返回 True 发布，False 跳过发布）"],
      ["reset", "重置 Indicator 与 Consolidator 状态"],
    ]) {
      methods.set(`self.${name}`, {
        label: `self.${name}`,
        type: "function",
        detail: "PythonIndicator · " + detail,
        apply: `self.${name}(`,
      });
    }
    return {
      from: token.from,
      options: [...methods.values()].filter((item) => item.label.startsWith(token.text)),
      validFor: /^self(?:\.[A-Za-z_]\w*){0,2}\.?$/,
    };
  }

  // 4. Top-level Consolidator & Indicator class completions
  const word = context.matchBefore(/\b[A-Za-z_]\w*$/);
  if (word && word.text.length >= 2) {
    const symbols = [
      { label: "PythonIndicator", type: "class", detail: "factorpool 因子基类", apply: "PythonIndicator" },
      { label: "TradeBarConsolidator", type: "class", detail: "LEAN 风格独立聚合器", apply: "TradeBarConsolidator(timedelta(minutes=5))" },
      { label: "BaseConsolidator", type: "class", detail: "自定义 Consolidator 扩展基类", apply: "BaseConsolidator" },
      { label: "timedelta", type: "function", detail: "datetime.timedelta 聚合周期", apply: "timedelta(minutes=5)" },
    ].filter((s) => s.label.toLowerCase().startsWith(word.text.toLowerCase()));
    if (symbols.length) {
      return { from: word.from, options: symbols };
    }
  }
  return null;
}

const outsideOperator = (source) => (context) =>
  context.matchBefore(/\bself(?:\.[A-Za-z_]\w*){0,2}\.?/) ? null : source(context);

function pythonGlobals(context) {
  const result = globalCompletion(context);
  return result && {
    ...result,
    options: result.options.filter((item) => !["abs", "min", "max", "pow"].includes(item.label)),
  };
}

onMounted(() => {
  view = new EditorView({
    parent: host.value,
    doc: props.modelValue,
    extensions: [
      basicSetup,
      python(),
      autocompletion({
        override: [factorPoolCompletion, outsideOperator(localCompletionSource), outsideOperator(pythonGlobals)],
      }),
      darculaTheme,
      EditorView.theme({
        "&": { height: "100%" },
        ".cm-scroller": {
          overflow: "auto",
          fontFamily: "monospace",
          lineHeight: "1.6",
          fontSize: "13px",
        },
        ".cm-content": { padding: "16px 0" },
      }),
      EditorView.updateListener.of((update) => {
        if (update.docChanged) emit("update:modelValue", update.state.doc.toString());
      }),
    ],
  });
});

watch(
  () => props.modelValue,
  (value) => {
    if (view && view.state.doc.toString() !== value) {
      view.dispatch({
        changes: { from: 0, to: view.state.doc.length, insert: value },
      });
    }
  },
);
onBeforeUnmount(() => view?.destroy());
</script>

<template>
  <div class="editor-wrapper">
    <div ref="host" class="editor-host"></div>
    <div v-if="resolveError" class="editor-diagnostic" role="alert">
      <strong>配置/语法诊断：</strong>{{ resolveError }}
    </div>
  </div>
</template>

<style scoped>
.editor-wrapper {
  flex: 1;
  min-height: 0;
  display: flex;
  flex-direction: column;
  height: 100%;
}
.editor-host {
  flex: 1;
  min-height: 0;
  overflow: hidden;
}
.editor-diagnostic {
  padding: 6px 12px;
  font-size: 12px;
  background: rgba(220, 38, 38, 0.16);
  border-top: 1px solid rgba(248, 113, 113, 0.45);
  color: #fecaca;
  font-family: Consolas, monospace;
}
</style>
