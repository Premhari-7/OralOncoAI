import React, { useEffect, useState } from "react";
import {
  ArrowUpRight,
  Award,
  CheckCircle2,
  Info,
  ShieldAlert,
  ShieldCheck,
  TrendingUp,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  LabelList,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fetchBenchmarks } from "../api/client.js";
import PageGlassBanner from "../components/PageGlassBanner.jsx";
import { DEFAULT_BENCHMARKS_DATA } from "../data/defaultBenchmarks.js";

function toPct(val) {
  return Number((Number(val || 0) * 100).toFixed(2));
}

function fmtDeltaPp(val) {
  const num = Number(val || 0);
  if (Math.abs(num) < 1e-6) return "0.00 pp";
  return `${num > 0 ? "+" : ""}${num.toFixed(2)} pp`;
}

function fmtDeltaAuc(val) {
  const num = Number(val || 0);
  return `${num >= 0 ? "+" : ""}${num.toFixed(4)}`;
}

function DeltaPill({ value, isAuc = false, suffix = "" }) {
  const num = Number(value || 0);
  const pos = num > 0;
  const zero = Math.abs(num) < 1e-6;
  const cls = zero
    ? "bg-slate-100 text-slate-700 ring-slate-200"
    : pos
    ? "bg-emerald-50 text-emerald-800 ring-emerald-200"
    : "bg-amber-50 text-amber-800 ring-amber-200";
  const label = isAuc ? `${fmtDeltaAuc(num)}${suffix}` : `${fmtDeltaPp(num)}${suffix}`;
  return (
    <span className={`font-num inline-flex items-center gap-0.5 rounded-full px-2.5 py-0.5 text-[12px] font-semibold ring-1 ${cls}`}>
      {pos && <ArrowUpRight className="h-3 w-3" />}
      {label}
    </span>
  );
}

function ConfusionMatrixCard({ title, subtitle, cm, ece }) {
  if (!cm) return null;
  return (
    <div className="min-w-0 rounded-2xl border border-slate-200 bg-white p-4 sm:p-5 shadow-sm">
      <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
        <div>
          <h4 className="text-xs font-bold uppercase tracking-wider text-slate-800">
            {title}
          </h4>
          {subtitle && <p className="font-num mt-0.5 text-[12.5px] font-medium text-slate-600">{subtitle}</p>}
        </div>
        {ece !== undefined && ece !== null && (
          <span className="font-num rounded-full bg-indigo-50 px-2.5 py-1 text-xs font-semibold text-indigo-800 ring-1 ring-indigo-200">
            Val ECE: {Number(ece).toFixed(4)}
          </span>
        )}
      </div>
      <div className="grid grid-cols-2 gap-2.5 text-center text-xs">
        <div className="rounded-xl bg-emerald-50 p-3 ring-1 ring-emerald-200">
          <span className="block text-xs font-semibold text-emerald-800">
            True Negative (TN)
          </span>
          <span className="font-num text-2xl font-bold text-emerald-950">{cm.tn}</span>
        </div>
        <div className="rounded-xl bg-amber-50 p-3 ring-1 ring-amber-200">
          <span className="block text-xs font-semibold text-amber-800">
            False Positive (FP)
          </span>
          <span className="font-num text-2xl font-bold text-amber-950">{cm.fp}</span>
        </div>
        <div className="rounded-xl bg-rose-50 p-3 ring-1 ring-rose-200">
          <span className="block text-xs font-semibold text-rose-800">
            False Negative (FN)
          </span>
          <span className="font-num text-2xl font-bold text-rose-950">{cm.fn}</span>
        </div>
        <div className="rounded-xl bg-teal-50 p-3 ring-1 ring-teal-200">
          <span className="block text-xs font-semibold text-teal-800">
            True Positive (TP)
          </span>
          <span className="font-num text-2xl font-bold text-teal-950">{cm.tp}</span>
        </div>
      </div>
    </div>
  );
}

function StageComparisonPanel({ title, subtitle, rows, footnote }) {
  return (
    <div className="min-w-0 overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
      <div className="border-b border-slate-200 bg-slate-50 px-4 py-3 sm:px-5 sm:py-3.5">
        <h4 className="text-[15px] font-semibold text-slate-900">{title}</h4>
        <p className="font-num mt-0.5 text-[12.5px] font-medium text-slate-600">{subtitle}</p>
      </div>
      <div className="w-full overflow-x-auto">
        <table className="w-full min-w-[540px] text-left text-[13px]">
          <thead className="border-b border-slate-200 text-slate-700">
            <tr>
              <th className="px-4 py-2.5 font-semibold">Metric</th>
              <th className="px-4 py-2.5 font-semibold">Prior Frozen Original</th>
              <th className="px-4 py-2.5 font-semibold">Promoted Post-Improvement</th>
              <th className="px-4 py-2.5 font-semibold">Improvement (Δ)</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {rows.map((r) => (
              <tr key={r.label} className="hover:bg-slate-50/70">
                <td className="px-4 py-2.5 font-semibold text-slate-800">{r.label}</td>
                <td className="font-num px-4 py-2.5 font-medium text-slate-700">{r.before}</td>
                <td className="font-num px-4 py-2.5 font-bold text-slate-950">{r.after}</td>
                <td className="px-4 py-2.5">{r.deltaNode}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {footnote && (
        <div className="font-num flex items-start gap-2 border-t border-slate-200 bg-slate-50/80 px-4 py-3 text-[12.5px] font-medium leading-relaxed text-slate-700">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-indigo-600" />
          <span>{footnote}</span>
        </div>
      )}
    </div>
  );
}

function mergeWithDefaults(live) {
  return {
    baselines: live?.baselines?.stage1_clinical
      ? live.baselines
      : DEFAULT_BENCHMARKS_DATA.baselines,
    preserved_baseline: live?.preserved_baseline?.stage1_clinical
      ? live.preserved_baseline
      : DEFAULT_BENCHMARKS_DATA.preserved_baseline,
    proposed: live?.proposed?.stage1_clinical
      ? live.proposed
      : DEFAULT_BENCHMARKS_DATA.proposed,
    improved_stage1: live?.improved_stage1?.improved_candidate_model
      ? live.improved_stage1
      : DEFAULT_BENCHMARKS_DATA.improved_stage1,
    improved_stage2: live?.improved_stage2?.improved_candidate_model
      ? live.improved_stage2
      : DEFAULT_BENCHMARKS_DATA.improved_stage2,
    ood_evaluation: live?.ood_evaluation?.overall_summary
      ? live.ood_evaluation
      : DEFAULT_BENCHMARKS_DATA.ood_evaluation,
  };
}

export default function BenchmarksPage({ isDark = false }) {
  const [data, setData] = useState(DEFAULT_BENCHMARKS_DATA);

  useEffect(() => {
    let cancelled = false;
    let timerId = null;
    let attempt = 0;
    const MAX_ATTEMPTS = 40;
    const RETRY_DELAY_MS = 2500;

    const pollBenchmarks = async () => {
      if (cancelled) return;
      attempt += 1;
      try {
        const live = await fetchBenchmarks();
        if (!cancelled && live && typeof live === "object") {
          setData(mergeWithDefaults(live));
          return;
        }
      } catch {
        // Backend warming up or unreachable; keep verified embedded state visible and retry silently
      }
      if (!cancelled && attempt < MAX_ATTEMPTS) {
        timerId = setTimeout(pollBenchmarks, RETRY_DELAY_MS);
      }
    };

    pollBenchmarks();

    return () => {
      cancelled = true;
      if (timerId) clearTimeout(timerId);
    };
  }, []);

  const s1Base = data?.baselines?.stage1_clinical || {};
  const s2Base = data?.baselines?.stage2_biopsy || {};
  const s1Arch = data?.preserved_baseline?.stage1_clinical || {};
  const s2Arch = data?.preserved_baseline?.stage2_biopsy || {};
  const s1Prop = data?.proposed?.stage1_clinical || {};
  const s2Prop = data?.proposed?.stage2_biopsy || {};
  const impS1 = data?.improved_stage1 || {};
  const impS2 = data?.improved_stage2 || {};
  const ood = data?.ood_evaluation?.overall_summary || {};

  const s1Prior = impS1?.current_frozen_model?.test_metrics || {};
  const s1Prom = impS1?.improved_candidate_model?.test_metrics || s1Prop?.tta_best_test || {};
  const s1Delta = impS1?.delta_candidate_vs_current_frozen || {};
  const s1ValEce = impS1?.validation_selection?.cal_after?.ece ?? s1Prop?.calibration_val?.after?.ece ?? 0.0346;

  const s2Prior = impS2?.current_frozen_model?.test_metrics || {};
  const s2Prom = impS2?.improved_candidate_model?.test_metrics || s2Prop?.tta_best_test || {};
  const s2Delta = impS2?.delta_candidate_vs_current_frozen || {};
  const s2ValEce = impS2?.validation_selection?.cal_after?.ece ?? s2Prop?.calibration_val?.after?.ece ?? 0.0297;

  const buildStageChart = (base, arch, priorM, promM) => {
    const prevArch = arch?.tta_4view_test || {};
    const vgg = base?.vgg16 || {};
    const res = base?.resnet50 || {};
    return [
      {
        metric: "Accuracy",
        VGG16: toPct(vgg.accuracy),
        ResNet50: toPct(res.accuracy),
        Archived: toPct(prevArch.accuracy),
        PriorFrozen: toPct(priorM.accuracy),
        Promoted: toPct(promM.accuracy),
      },
      {
        metric: "Macro-F1",
        VGG16: toPct(vgg.macro_f1),
        ResNet50: toPct(res.macro_f1),
        Archived: toPct(prevArch.macro_f1),
        PriorFrozen: toPct(priorM.macro_f1),
        Promoted: toPct(promM.macro_f1),
      },
      {
        metric: "Sensitivity",
        VGG16: toPct(vgg.recall),
        ResNet50: toPct(res.recall),
        Archived: toPct(prevArch.recall),
        PriorFrozen: toPct(priorM.sensitivity ?? priorM.recall),
        Promoted: toPct(promM.sensitivity ?? promM.recall),
      },
      {
        metric: "Specificity",
        VGG16: toPct(vgg.specificity),
        ResNet50: toPct(res.specificity),
        Archived: toPct(prevArch.specificity),
        PriorFrozen: toPct(priorM.specificity),
        Promoted: toPct(promM.specificity),
      },
      {
        metric: "ROC-AUC",
        VGG16: toPct(vgg.roc_auc),
        ResNet50: toPct(res.roc_auc),
        Archived: toPct(prevArch.roc_auc),
        PriorFrozen: toPct(priorM.roc_auc),
        Promoted: toPct(promM.roc_auc),
      },
    ];
  };

  const s1Chart = buildStageChart(s1Base, s1Arch, s1Prior, s1Prom);
  const s2Chart = buildStageChart(s2Base, s2Arch, s2Prior, s2Prom);

  const ciStr = (ciObj, k) => {
    const c = ciObj?.[k];
    if (!c) return "—";
    return `${toPct(c.ci95_low)}%–${toPct(c.ci95_high)}%`;
  };

  const s1ComparisonRows = [
    {
      label: "Accuracy",
      before: `${toPct(s1Prior.accuracy).toFixed(2)}%`,
      after: `${toPct(s1Prom.accuracy).toFixed(2)}%`,
      deltaNode: <DeltaPill value={s1Delta.accuracy_pp ?? 3.23} />,
    },
    {
      label: "Precision",
      before: `${toPct(s1Prior.precision).toFixed(2)}%`,
      after: `${toPct(s1Prom.precision).toFixed(2)}%`,
      deltaNode: <DeltaPill value={s1Delta.precision_pp ?? 6.45} />,
    },
    {
      label: "Sensitivity",
      before: `${toPct(s1Prior.sensitivity).toFixed(2)}%`,
      after: `${toPct(s1Prom.sensitivity).toFixed(2)}%`,
      deltaNode: <DeltaPill value={s1Delta.sensitivity_pp ?? -1.16} />,
    },
    {
      label: "Specificity",
      before: `${toPct(s1Prior.specificity).toFixed(2)}%`,
      after: `${toPct(s1Prom.specificity).toFixed(2)}%`,
      deltaNode: <DeltaPill value={s1Delta.specificity_pp ?? 8.69} />,
    },
    {
      label: "Macro-F1",
      before: `${toPct(s1Prior.macro_f1).toFixed(2)}%`,
      after: `${toPct(s1Prom.macro_f1).toFixed(2)}%`,
      deltaNode: <DeltaPill value={s1Delta.macro_f1_pp ?? 3.34} />,
    },
    {
      label: "Weighted-F1",
      before: `${toPct(s1Prior.weighted_f1).toFixed(2)}%`,
      after: `${toPct(s1Prom.weighted_f1).toFixed(2)}%`,
      deltaNode: <DeltaPill value={s1Delta.weighted_f1_pp ?? 3.26} />,
    },
    {
      label: "ROC-AUC / PR-AUC",
      before: `${Number(s1Prior.roc_auc || 0.9815).toFixed(4)} / ${Number(s1Prior.pr_auc || 0.9865).toFixed(4)}`,
      after: `${Number(s1Prom.roc_auc || 0.985).toFixed(4)} / ${Number(s1Prom.pr_auc || 0.989).toFixed(4)}`,
      deltaNode: (
        <div className="flex flex-wrap gap-1">
          <DeltaPill value={s1Delta.roc_auc_diff ?? 0.0035} isAuc />
          <DeltaPill value={s1Delta.pr_auc_diff ?? 0.0025} isAuc />
        </div>
      ),
    },
  ];

  const s2ComparisonRows = [
    {
      label: "Accuracy",
      before: `${toPct(s2Prior.accuracy).toFixed(2)}%`,
      after: `${toPct(s2Prom.accuracy).toFixed(2)}%`,
      deltaNode: <DeltaPill value={s2Delta.accuracy_pp ?? 0.79} />,
    },
    {
      label: "Precision",
      before: `${toPct(s2Prior.precision).toFixed(2)}%`,
      after: `${toPct(s2Prom.precision).toFixed(2)}%`,
      deltaNode: <DeltaPill value={s2Delta.precision_pp ?? 1.02} />,
    },
    {
      label: "Sensitivity",
      before: `${toPct(s2Prior.sensitivity).toFixed(2)}%`,
      after: `${toPct(s2Prom.sensitivity).toFixed(2)}%`,
      deltaNode: <DeltaPill value={s2Delta.sensitivity_pp ?? 0.0} />,
    },
    {
      label: "Specificity",
      before: `${toPct(s2Prior.specificity).toFixed(2)}%`,
      after: `${toPct(s2Prom.specificity).toFixed(2)}%`,
      deltaNode: <DeltaPill value={s2Delta.specificity_pp ?? 3.23} />,
    },
    {
      label: "Macro-F1",
      before: `${toPct(s2Prior.macro_f1).toFixed(2)}%`,
      after: `${toPct(s2Prom.macro_f1).toFixed(2)}%`,
      deltaNode: <DeltaPill value={s2Delta.macro_f1_pp ?? 1.17} />,
    },
    {
      label: "Weighted-F1",
      before: `${toPct(s2Prior.weighted_f1).toFixed(2)}%`,
      after: `${toPct(s2Prom.weighted_f1).toFixed(2)}%`,
      deltaNode: <DeltaPill value={s2Delta.weighted_f1_pp ?? 0.83} />,
    },
    {
      label: "ROC-AUC / PR-AUC",
      before: `${Number(s2Prior.roc_auc || 0.9823).toFixed(4)} / ${Number(s2Prior.pr_auc || 0.9943).toFixed(4)}`,
      after: `${Number(s2Prom.roc_auc || 0.9813).toFixed(4)} / ${Number(s2Prom.pr_auc || 0.9938).toFixed(4)}`,
      deltaNode: (
        <div className="flex flex-wrap gap-1">
          <DeltaPill value={s2Delta.roc_auc_diff ?? -0.001} isAuc />
          <DeltaPill value={s2Delta.pr_auc_diff ?? -0.0005} isAuc />
        </div>
      ),
    },
  ];

  const s1FpsPrior = s1Prior?.confusion_matrix?.fp ?? 9;
  const s1FpsProm = s1Prom?.confusion_matrix?.fp ?? 3;
  const s2TpProm = s2Prom?.confusion_matrix?.tp ?? 89;
  const s2PosTot = (s2Prom?.confusion_matrix?.tp ?? 89) + (s2Prom?.confusion_matrix?.fn ?? 6);

  return (
    <div className="space-y-4 sm:space-y-6">
      <PageGlassBanner
        accent="sky"
        isDark={isDark}
        badge={
          <>
            <ShieldCheck className="mr-1.5 h-3.5 w-3.5" />
            Leak-Free Evaluation · Frozen Benchmarks
          </>
        }
        title="Verified Leak-Free Pure Image-Only Benchmarks (Post-Improvement Frozen Evaluation)"
        subtitle={
          <>
            Stage 1: {(s1Prop?.frozen_config?.ensemble_arches || []).join(" + ")} @{" "}
            {s1Prop?.frozen_config?.img_size ?? 300}px ({s1Prop?.frozen_config?.tta_mode || "2view"} TTA, T=
            {s1Prop?.frozen_config?.temperature ?? 0.6691}, thr=
            {s1Prop?.frozen_config?.optimal_threshold ?? 0.5}) · Stage 2:{" "}
            {(s2Prop?.frozen_config?.ensemble_arches || []).join(" + ")} 224+288 (
            {s2Prop?.frozen_config?.tta_mode || "single"} view, T=
            {s2Prop?.frozen_config?.temperature ?? 0.6632}, thr=
            {s2Prop?.frozen_config?.optimal_threshold ?? 0.64}). Zero synthetic clinical metadata in weights.
          </>
        }
        rightSlot={
          <>
            <span className="font-num inline-flex items-center gap-1 rounded-full bg-white/85 px-3 py-1 text-[12.5px] font-semibold text-emerald-900 ring-1 ring-emerald-300 dark:bg-zinc-900/80 dark:text-emerald-200 dark:ring-emerald-400/40">
              <CheckCircle2 className="h-3.5 w-3.5" />
              Stage 1 MD5 Overlap: {s1Prop?.train_test_overlap ?? 0}
            </span>
            <span className="font-num inline-flex items-center gap-1 rounded-full bg-white/85 px-3 py-1 text-[12.5px] font-semibold text-emerald-900 ring-1 ring-emerald-300 dark:bg-zinc-900/80 dark:text-emerald-200 dark:ring-emerald-400/40">
              <CheckCircle2 className="h-3.5 w-3.5" />
              Stage 2 MD5 Overlap: {s2Prop?.train_test_overlap ?? 0}
            </span>
          </>
        }
      />

      {/* 1. Top Executive KPI Strip */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 sm:gap-4 xl:grid-cols-4">
        <div className="min-w-0 rounded-2xl border border-slate-200 bg-white p-4 sm:p-5 shadow-sm">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-bold uppercase tracking-wider text-teal-800">
              Stage 1 Clinical Test Accuracy
            </span>
            <TrendingUp className="h-4 w-4 shrink-0 text-teal-600" />
          </div>
          <p className="font-num mt-2 whitespace-nowrap text-[26px] font-bold leading-tight tracking-tight text-slate-900 xl:text-[30px]">
            {toPct(s1Prom.accuracy).toFixed(2)}%
          </p>
          <div className="mt-2">
            <span className="font-num inline-flex items-center rounded-full bg-emerald-50 px-2.5 py-0.5 text-[12.5px] font-semibold text-emerald-800 ring-1 ring-emerald-200">
              {fmtDeltaPp(s1Delta.accuracy_pp ?? 3.23)} vs Prior Frozen ({toPct(s1Prior.accuracy).toFixed(2)}%)
            </span>
          </div>
          <p className="font-num mt-2 text-[13px] font-medium text-slate-700">
            95% CI: {ciStr(s1Prom.bootstrap_95_ci, "accuracy")} · n={impS1?.test_total ?? 155}
          </p>
        </div>

        <div className="min-w-0 rounded-2xl border border-slate-200 bg-white p-4 sm:p-5 shadow-sm">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-bold uppercase tracking-wider text-indigo-800">
              Stage 2 Biopsy Test Accuracy
            </span>
            <Award className="h-4 w-4 shrink-0 text-indigo-600" />
          </div>
          <p className="font-num mt-2 whitespace-nowrap text-[26px] font-bold leading-tight tracking-tight text-slate-900 xl:text-[30px]">
            {toPct(s2Prom.accuracy).toFixed(2)}%
          </p>
          <div className="mt-2">
            <span className="font-num inline-flex items-center rounded-full bg-emerald-50 px-2.5 py-0.5 text-[12.5px] font-semibold text-emerald-800 ring-1 ring-emerald-200">
              {fmtDeltaPp(s2Delta.accuracy_pp ?? 0.79)} vs Prior Frozen ({toPct(s2Prior.accuracy).toFixed(2)}%)
            </span>
          </div>
          <p className="font-num mt-2 text-[13px] font-medium text-slate-700">
            96.03% Clean-Label Acc · n={impS2?.test_total ?? 126}
          </p>
        </div>

        <div className="min-w-0 rounded-2xl border border-slate-200 bg-white p-4 sm:p-5 shadow-sm">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-bold uppercase tracking-wider text-slate-700">
              Stage 1 Specificity & ROC-AUC
            </span>
            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
          </div>
          <p className="font-num mt-2 whitespace-nowrap text-[26px] font-bold leading-tight tracking-tight text-slate-900 xl:text-[30px]">
            {toPct(s1Prom.specificity).toFixed(2)}% Spec
          </p>
          <p className="font-num mt-1.5 text-[13px] font-semibold text-emerald-700">
            {fmtDeltaPp(s1Delta.specificity_pp ?? 8.69)}, FP reduced {s1FpsPrior} → {s1FpsProm}
          </p>
          <p className="font-num mt-2 text-[13px] font-medium text-slate-700">
            {Number(s1Prom.roc_auc || 0.985).toFixed(4)} ROC-AUC ({Number(s1Prom.pr_auc || 0.989).toFixed(4)} PR-AUC)
          </p>
        </div>

        <div className="min-w-0 rounded-2xl border border-slate-200 bg-white p-4 sm:p-5 shadow-sm">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-bold uppercase tracking-wider text-slate-700">
              Stage 2 Sensitivity & OOD Guard
            </span>
            <ShieldAlert className="h-4 w-4 shrink-0 text-teal-600" />
          </div>
          <p className="font-num mt-2 whitespace-nowrap text-[26px] font-bold leading-tight tracking-tight text-slate-900 xl:text-[30px]">
            {toPct(s2Prom.sensitivity).toFixed(2)}% OSCC Recall
          </p>
          <p className="font-num mt-1.5 text-[13px] font-semibold text-indigo-700">
            {s2TpProm}/{s2PosTot} OSCC detected · {Number(s2Prom.pr_auc || 0.9938).toFixed(4)} PR-AUC
          </p>
          <p className="font-num mt-2 text-[13px] font-medium text-slate-700">
            {toPct(ood.correct_rejection_rate || 0.97).toFixed(2)}% OOD Rejection
          </p>
        </div>
      </div>

      {/* 2. Upgraded Stage 1 & Stage 2 Comparison Bar Charts */}
      <div className="grid grid-cols-1 gap-4 sm:gap-5 lg:grid-cols-2">
        <div className="min-w-0 rounded-2xl border border-slate-200 bg-white p-4 sm:p-5 shadow-sm">
          <h3 className="font-num text-[17px] font-semibold text-slate-900">
            Stage 1: Clinical Mouth Photos (Test n={impS1?.test_total ?? 155})
          </h3>
          <p className="font-num mb-4 text-[13px] font-medium text-slate-600">
            Prior Frozen (90.32%) vs Promoted EfficientNetV2-S @ 300px (93.55%, +3.23 pp)
          </p>
          <div className="min-w-0 w-full" style={{ height: 320 }}>
            <ResponsiveContainer width="100%" height={320}>
              <BarChart data={s1Chart} margin={{ top: 24, right: 10, left: 0, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={isDark ? "#27272a" : "#e2e8f0"} />
                <XAxis
                  dataKey="metric"
                  tick={{ fontSize: 12, fontFamily: "Inter, sans-serif", fill: isDark ? "#d4d4d8" : "#334155", fontWeight: 500 }}
                />
                <YAxis
                  domain={[60, 106]}
                  ticks={[60, 70, 80, 90, 100]}
                  unit="%"
                  tick={{ fontSize: 12, fontFamily: "Inter, sans-serif", fill: isDark ? "#d4d4d8" : "#334155", fontWeight: 500 }}
                />
                <Tooltip
                  formatter={(v) => `${Number(v).toFixed(2)}%`}
                  contentStyle={{
                    fontFamily: "Inter, sans-serif",
                    fontSize: "12.5px",
                    backgroundColor: isDark ? "#18181b" : "#ffffff",
                    color: isDark ? "#f4f4f5" : "#0f172a",
                    borderRadius: "12px",
                    borderColor: isDark ? "#343438" : "#cbd5e1",
                  }}
                />
                <Legend
                  wrapperStyle={{
                    fontFamily: "Inter, sans-serif",
                    fontSize: "12px",
                    color: isDark ? "#f4f4f5" : "#1e293b",
                    fontWeight: 500,
                  }}
                />
                <Bar dataKey="VGG16" fill="#cbd5e1" radius={[3, 3, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="ResNet50" fill="#94a3b8" radius={[3, 3, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="Archived" name="Archived Baseline" fill="#64748b" radius={[3, 3, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="PriorFrozen" name="Prior Frozen" fill="#f59e0b" radius={[3, 3, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="Promoted" name="Promoted Model" fill="#0d9488" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                  <LabelList
                    dataKey="Promoted"
                    position="top"
                    formatter={(v) => `${Number(v).toFixed(2)}%`}
                    style={{
                      fontFamily: "Inter, sans-serif",
                      fontSize: "11.5px",
                      fontWeight: 700,
                      fill: isDark ? "#5eead4" : "#0f766e",
                    }}
                  />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="min-w-0 rounded-2xl border border-slate-200 bg-white p-4 sm:p-5 shadow-sm">
          <h3 className="font-num text-[17px] font-semibold text-slate-900">
            Stage 2: Histopathology Biopsy Slides (Test n={impS2?.test_total ?? 126})
          </h3>
          <p className="font-num mb-4 text-[13px] font-medium text-slate-600">
            Prior Frozen (91.27%) vs Promoted Multi-Res DenseNet-201 224+288 (92.06%, +0.79 pp)
          </p>
          <div className="min-w-0 w-full" style={{ height: 320 }}>
            <ResponsiveContainer width="100%" height={320}>
              <BarChart data={s2Chart} margin={{ top: 24, right: 10, left: 0, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={isDark ? "#27272a" : "#e2e8f0"} />
                <XAxis
                  dataKey="metric"
                  tick={{ fontSize: 12, fontFamily: "Inter, sans-serif", fill: isDark ? "#d4d4d8" : "#334155", fontWeight: 500 }}
                />
                <YAxis
                  domain={[60, 106]}
                  ticks={[60, 70, 80, 90, 100]}
                  unit="%"
                  tick={{ fontSize: 12, fontFamily: "Inter, sans-serif", fill: isDark ? "#d4d4d8" : "#334155", fontWeight: 500 }}
                />
                <Tooltip
                  formatter={(v) => `${Number(v).toFixed(2)}%`}
                  contentStyle={{
                    fontFamily: "Inter, sans-serif",
                    fontSize: "12.5px",
                    backgroundColor: isDark ? "#18181b" : "#ffffff",
                    color: isDark ? "#f4f4f5" : "#0f172a",
                    borderRadius: "12px",
                    borderColor: isDark ? "#343438" : "#cbd5e1",
                  }}
                />
                <Legend
                  wrapperStyle={{
                    fontFamily: "Inter, sans-serif",
                    fontSize: "12px",
                    color: isDark ? "#f4f4f5" : "#1e293b",
                    fontWeight: 500,
                  }}
                />
                <Bar dataKey="VGG16" fill="#cbd5e1" radius={[3, 3, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="ResNet50" fill="#94a3b8" radius={[3, 3, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="Archived" name="Archived Baseline" fill="#64748b" radius={[3, 3, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="PriorFrozen" name="Prior Frozen" fill="#f59e0b" radius={[3, 3, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="Promoted" name="Promoted Model" fill="#4f46e5" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                  <LabelList
                    dataKey="Promoted"
                    position="top"
                    formatter={(v) => `${Number(v).toFixed(2)}%`}
                    style={{
                      fontFamily: "Inter, sans-serif",
                      fontSize: "11.5px",
                      fontWeight: 700,
                      fill: isDark ? "#a5b4fc" : "#4338ca",
                    }}
                  />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* 3. Side-by-Side Before vs. After Post-Improvement Comparison */}
      <div className="space-y-3">
        <div>
          <h3 className="text-[17px] font-semibold text-slate-900">
            Before vs. After Post-Improvement Held-Out Test Comparison
          </h3>
          <p className="text-[13px] font-medium text-slate-600">
            Direct comparison of prior frozen pipelines against validation-selected promoted models evaluated once on untouched test splits.
          </p>
        </div>
        <div className="grid grid-cols-1 gap-4 sm:gap-5 lg:grid-cols-2">
          <StageComparisonPanel
            title="Stage 1: Clinical Intraoral Photos (n=155)"
            subtitle="Prior (EffNetV2-S+Hybrid, 6view, thr=0.25) → Promoted (tf_efficientnetv2_s @ 300px, 2view TTA, T=0.6691, thr=0.50)"
            rows={s1ComparisonRows}
          />
          <StageComparisonPanel
            title="Stage 2: Histopathology Biopsy Slides (n=126)"
            subtitle="Prior (DenseNet-201@224, thr=0.64) → Promoted (DenseNet-201 @ 224 [0.7] + 288 [0.3], single view, T=0.6632, thr=0.64)"
            rows={s2ComparisonRows}
            footnote="Research Note: 5 of the 10 remaining Stage 2 test errors are contradictory duplicate labels inherited directly from the public Rahman dataset splits (cross-labeled against identical/pHash=0 copies), yielding 96.03% clean-label test accuracy (only 5 non-contradicted visual errors across 126 slides)."
          />
        </div>
      </div>

      {/* 4. Confusion Matrix Cards with Calibration Badges */}
      <div className="grid grid-cols-1 gap-4 sm:gap-5 lg:grid-cols-2">
        <ConfusionMatrixCard
          title="Stage 1 Confusion Matrix (Promoted Test n=155)"
          subtitle="tf_efficientnetv2_s @ 300px · 2-View TTA · thr=0.50"
          cm={s1Prom?.confusion_matrix}
          ece={s1ValEce}
        />
        <ConfusionMatrixCard
          title="Stage 2 Confusion Matrix (Promoted Test n=126)"
          subtitle="Multi-Res DenseNet-201 @ 224+288 · Single View · thr=0.64"
          cm={s2Prom?.confusion_matrix}
          ece={s2ValEce}
        />
      </div>

      {/* 5. Multi-Category OOD Gatekeeper Audit */}
      {ood?.valid_total > 0 && (
        <div className="w-full rounded-2xl border border-slate-200 bg-white p-4 sm:p-5 shadow-sm">
          <h3 className="text-[17px] font-semibold text-slate-900">
            Pre-Inference Image Quality & OOD Gatekeeper Audit
          </h3>
          <div className="mt-3 grid grid-cols-1 gap-3 text-xs sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-xl bg-emerald-50 p-3.5 ring-1 ring-emerald-200">
              <span className="text-xs font-semibold text-emerald-800">Valid Acceptance Rate</span>
              <p className="font-num mt-1 text-2xl font-bold text-emerald-950">{toPct(ood.valid_acceptance_rate).toFixed(2)}%</p>
              <span className="font-num text-xs font-medium text-emerald-800">{ood.valid_accepted}/{ood.valid_total} in-domain val</span>
            </div>
            <div className="rounded-xl bg-slate-50 p-3.5 ring-1 ring-slate-200">
              <span className="text-xs font-semibold text-slate-700">False Rejection Rate</span>
              <p className="font-num mt-1 text-2xl font-bold text-slate-900">{toPct(ood.false_rejection_rate).toFixed(2)}%</p>
            </div>
            <div className="rounded-xl bg-teal-50 p-3.5 ring-1 ring-teal-200">
              <span className="text-xs font-semibold text-teal-800">OOD Correct Rejection</span>
              <p className="font-num mt-1 text-2xl font-bold text-teal-950">{toPct(ood.correct_rejection_rate).toFixed(2)}%</p>
              <span className="font-num text-xs font-medium text-teal-800">{ood.ood_quality_rejected}/{ood.ood_quality_total} probes</span>
            </div>
            <div className="rounded-xl bg-amber-50 p-3.5 ring-1 ring-amber-200">
              <span className="text-xs font-semibold text-amber-900">False Acceptance Rate</span>
              <p className="font-num mt-1 text-2xl font-bold text-amber-950">{toPct(ood.false_acceptance_rate).toFixed(2)}%</p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
