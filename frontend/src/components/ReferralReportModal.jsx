import React, { useEffect, useMemo, useState } from "react";
import { createPortal } from "react-dom";
import { Check, FileX2, Layers, Printer, ShieldAlert, Trash2, X } from "lucide-react";
import { deletePatientRecords, deleteScanRecord, fetchHistory } from "../api/client.js";
import HoldButton from "./HoldButton.jsx";
import { formatDateTime12 } from "../utils/formatDateTime.js";
import { normalizePatientId, normalizePatientName } from "../utils/patientNormalize.js";

function normalizePid(pid) {
  return normalizePatientId(pid);
}

function normalizeName(name) {
  return normalizePatientName(name);
}

function normalizeStage(stage) {
  const s = String(stage || "").trim().toLowerCase();
  if (
    s === "stage2_biopsy" ||
    s === "stage2" ||
    s === "biopsy" ||
    s.includes("stage 2")
  ) {
    return "stage2_biopsy";
  }
  return "stage1_clinical";
}

function getScanKey(r) {
  if (!r) return "";
  return String(r.scan_id || r._id || r.created_at || r.timestamp || "");
}

function formatModelBadge(record) {
  const rawArch = String(record?.architecture_summary || "").toLowerCase();
  const ttaRaw = String(record?.tta_mode || "single").toLowerCase();
  const ttaLabel =
    ttaRaw === "2view"
      ? "2-View"
      : ttaRaw === "single"
      ? "Single-View"
      : `${ttaRaw.toUpperCase()} TTA`;

  if (rawArch.includes("tf_efficientnetv2_s")) {
    return `EfficientNetV2-S · 300px · ${ttaLabel}`;
  }
  if (rawArch.includes("densenet201")) {
    return rawArch.includes("288")
      ? `DenseNet-201 · 224+288px · ${ttaLabel}`
      : `DenseNet-201 · 224px · ${ttaLabel}`;
  }
  return `${record?.architecture_summary || "Pure Visual Model"} · ${ttaLabel}`;
}

function getVisualPct(record) {
  if (!record) return 0;
  return (
    record.visual_malignant_percent ??
    Number((Number(record.visual_malignant_probability || 0) * 100).toFixed(2))
  );
}

function getTimestampMs(record) {
  const t = Date.parse(record?.created_at || record?.timestamp || "");
  return Number.isNaN(t) ? 0 : t;
}

function triageBadgeClass(triage) {
  if (triage === "High Malignant Risk") {
    return "bg-rose-50 text-rose-700 ring-1 ring-rose-200";
  }
  if (triage === "Moderate Dysplasia Risk") {
    return "bg-amber-50 text-amber-700 ring-1 ring-amber-200";
  }
  if (triage === "Low Risk") {
    return "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200";
  }
  return "bg-slate-100 text-slate-600 ring-1 ring-slate-200";
}

function triageTextClass(triage) {
  if (triage === "High Malignant Risk") return "text-rose-600";
  if (triage === "Moderate Dysplasia Risk") return "text-amber-600";
  if (triage === "Low Risk") return "text-emerald-600";
  return "text-slate-600";
}

function StageNotTakenCard({ stageNum, inCombined = false }) {
  const isStage2 = stageNum === 2;
  const heading = inCombined
    ? isStage2
      ? "Section 2 · Stage 2 Histopathology Biopsy — Not Taken"
      : "Section 1 · Stage 1 Intraoral Screening — Not Taken"
    : isStage2
    ? "Stage 2 Histopathology Biopsy: Not Taken for this patient"
    : "Stage 1 Intraoral Screening: Not Taken for this patient";

  const detail = isStage2
    ? "No biopsy slide has been uploaded or analyzed for this Patient ID yet."
    : "No clinical intraoral mouth photo has been uploaded or analyzed for this Patient ID yet.";

  return (
    <section className="report-muted-banner print-avoid-break print-not-taken-card rounded-xl border border-dashed border-slate-300 bg-slate-50 p-4 text-slate-900 dark:border-zinc-700 dark:bg-zinc-900/95 dark:text-zinc-100">
      <div className="flex items-start gap-3">
        <div className="report-icon-box mt-0.5 rounded-lg border border-slate-300 bg-white p-2 text-slate-600 dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-200">
          <FileX2 className="h-4 w-4" />
        </div>
        <div>
          <p className="report-banner-title text-[13px] font-bold text-slate-900 dark:text-white">{heading}</p>
          <p className="report-banner-subtitle mt-1 text-xs font-medium text-slate-600 dark:text-slate-300">{detail}</p>
        </div>
      </div>
    </section>
  );
}

function StageResultSection({ stageNum, stageRecord }) {
  if (!stageRecord) return null;

  const isStage2 = stageNum === 2;
  const visualPct = getVisualPct(stageRecord);
  const thrPct = (
    Number(stageRecord.threshold_used ?? (isStage2 ? 0.64 : 0.5)) * 100
  ).toFixed(0);
  const spreadPct = stageRecord.multi_view_spread_percent ?? 0;
  const isCancerous = stageRecord.prediction_label === "cancerous";

  return (
    <section className="print-avoid-break print-stage-block rounded-xl border border-slate-200 bg-white p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <span
            className={`font-num rounded-md px-2 py-0.5 text-xs font-bold uppercase tracking-wider ${
              isStage2
                ? "bg-indigo-50 text-indigo-700 ring-1 ring-indigo-200"
                : "bg-teal-50 text-teal-700 ring-1 ring-teal-200"
            }`}
          >
            {isStage2
              ? "Section 2 · Stage 2: Histopathology Biopsy Confirmation"
              : "Section 1 · Stage 1: Clinical Mouth Photo Screening"}
          </span>
          <span className="font-num rounded-md bg-slate-100 px-2 py-0.5 text-xs font-semibold text-slate-700">
            {formatModelBadge(stageRecord)}
          </span>
        </div>
        <div className="flex items-center gap-2 text-xs">
          <span className="font-num font-medium text-slate-600">{stageRecord.scan_id}</span>
          <span
            className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${triageBadgeClass(
              stageRecord.triage_recommendation
            )}`}
          >
            {stageRecord.triage_recommendation}
          </span>
        </div>
      </div>

      {/* Metrics row */}
      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-baseline gap-2.5">
          <span className="font-num text-2xl font-bold text-slate-900">
            {visualPct}%
          </span>
          <span
            className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
              isCancerous
                ? "bg-rose-50 text-rose-700 ring-1 ring-rose-200"
                : "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200"
            }`}
          >
            {isCancerous ? "Suspicious / Malignant" : "Non-Cancerous"}
          </span>
        </div>
        <div className="font-num flex flex-wrap items-center gap-3 text-[13px] font-medium text-slate-700">
          <span>
            Threshold: <strong className="font-semibold text-slate-900 dark:text-white">{thrPct}%</strong>
          </span>
          <span>
            Spread: <strong className="font-semibold text-slate-900 dark:text-white">±{spreadPct}%</strong>
          </span>
          {stageRecord.created_at && (
            <span className="text-xs font-medium text-slate-600">
              {formatDateTime12(stageRecord.created_at)}
            </span>
          )}
        </div>
      </div>

      {/* Specimen & Grad-CAM++ side-by-side */}
      {stageRecord.original_image_b64 && stageRecord.gradcam_image_b64 && (
        <div className="print-images-grid mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2 print:grid-cols-2">
          <div className="print-image-card overflow-hidden rounded-lg border border-slate-200 bg-white">
            <div className="print-image-frame mx-auto aspect-square w-full max-w-[220px] overflow-hidden bg-slate-100">
              <img
                src={`data:image/png;base64,${stageRecord.original_image_b64}`}
                alt={isStage2 ? "Stage 2 Biopsy Slide" : "Stage 1 Mouth Specimen"}
                width={220}
                height={220}
                decoding="async"
                className="print-specimen-img h-full w-full transform-gpu object-cover will-change-transform"
              />
            </div>
            <p className="print-image-caption border-t border-slate-200 bg-slate-50 px-2.5 py-1 text-center text-[11px] font-semibold text-slate-600">
              {isStage2 ? "Stage 2 Biopsy Slide" : "Stage 1 Mouth Specimen"}
            </p>
          </div>

          <div className="print-image-card overflow-hidden rounded-lg border border-slate-200 bg-white">
            <div className="print-image-frame mx-auto aspect-square w-full max-w-[220px] overflow-hidden bg-slate-100">
              <img
                src={`data:image/png;base64,${stageRecord.gradcam_image_b64}`}
                alt={
                  isStage2
                    ? "Stage 2 Grad-CAM++ Saliency"
                    : "Stage 1 Grad-CAM++ Saliency"
                }
                width={220}
                height={220}
                decoding="async"
                className="print-specimen-img h-full w-full transform-gpu object-cover will-change-transform"
              />
            </div>
            <p className="print-image-caption border-t border-slate-200 bg-slate-50 px-2.5 py-1 text-center text-[11px] font-semibold text-teal-700">
              {isStage2
                ? "Stage 2 Grad-CAM++ Saliency"
                : "Stage 1 Grad-CAM++ Saliency"}
            </p>
          </div>
        </div>
      )}
    </section>
  );
}

export default function ReferralReportModal({
  record,
  allRecords = [],
  onClose,
  onDeleted,
  onNotify,
}) {
  const clickedStage = normalizeStage(record?.stage);
  const clickedKey = getScanKey(record);
  const targetPid = normalizePid(record?.patient_id);
  const targetName = normalizeName(record?.patient_name);

  const [fetchedPatientRecords, setFetchedPatientRecords] = useState([]);
  const [deleting, setDeleting] = useState(false);
  const [reportMode, setReportMode] = useState(() =>
    clickedStage === "stage2_biopsy" ? "biopsy" : "intraoral"
  );

  // Lock initial tab directly to the clicked scan's stage on open
  useEffect(() => {
    if (!record) return;
    setReportMode(clickedStage === "stage2_biopsy" ? "biopsy" : "intraoral");
    setFetchedPatientRecords([]);
  }, [clickedKey, clickedStage, targetPid, targetName, record]);

  // Fetch saved records for this patient_id to check if counterpart stage actually exists
  useEffect(() => {
    if (!record || !targetPid) return undefined;
    let cancelled = false;

    fetchHistory({ search: String(record.patient_id || "").trim(), limit: 200 })
      .then((res) => {
        if (cancelled) return;
        const rows = Array.isArray(res?.records) ? res.records : [];
        setFetchedPatientRecords(rows);
      })
      .catch(() => {
        // Fallback smoothly to in-memory records + clicked scan
      });

    return () => {
      cancelled = true;
    };
  }, [record, targetPid]);

  // Lock background page scroll while modal is open and sync sticky navbar
  const hasRecord = Boolean(record);
  useEffect(() => {
    if (!hasRecord) return undefined;

    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    window.dispatchEvent(new CustomEvent("oralonco-report-modal", { detail: { open: true } }));

    return () => {
      document.body.style.overflow = prevOverflow;
      window.dispatchEvent(new CustomEvent("oralonco-report-modal", { detail: { open: false } }));
    };
  }, [hasRecord]);

  // Print class lifecycle & Escape key close
  useEffect(() => {
    if (!record) return undefined;

    const handleBeforePrint = () => {
      document.body.classList.add("printing-single-report");
    };
    const handleAfterPrint = () => {
      document.body.classList.remove("printing-single-report");
    };
    const handleKeyDown = (e) => {
      if (e.key === "Escape") onClose?.();
    };

    window.addEventListener("beforeprint", handleBeforePrint);
    window.addEventListener("afterprint", handleAfterPrint);
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("beforeprint", handleBeforePrint);
      window.removeEventListener("afterprint", handleAfterPrint);
      window.removeEventListener("keydown", handleKeyDown);
      document.body.classList.remove("printing-single-report");
    };
  }, [record, onClose]);

  // Lock onto the exact clicked scan for its own stage; only fill counterpart if BOTH patient_id AND patient_name match
  const { intraoralScan, biopsyScan } = useMemo(() => {
    if (!record) return { intraoralScan: null, biopsyScan: null };

    const byKey = new Map();
    const pool = [...allRecords, ...fetchedPatientRecords];
    for (const item of pool) {
      const itemPid = normalizePid(item?.patient_id ?? item?.patientId);
      const itemName = normalizeName(item?.patient_name ?? item?.patientName);
      if (!item || itemPid !== targetPid || itemName !== targetName) {
        continue;
      }
      const k = getScanKey(item);
      if (k) byKey.set(k, item);
    }

    const sortedCandidates = Array.from(byKey.values()).sort(
      (a, b) => getTimestampMs(b) - getTimestampMs(a)
    );

    if (clickedStage === "stage1_clinical") {
      const matchingS2 =
        sortedCandidates.find((r) => normalizeStage(r.stage) === "stage2_biopsy") ||
        null;
      return { intraoralScan: record, biopsyScan: matchingS2 };
    }

    const matchingS1 =
      sortedCandidates.find((r) => normalizeStage(r.stage) === "stage1_clinical") ||
      null;
    return { intraoralScan: matchingS1, biopsyScan: record };
  }, [record, clickedStage, allRecords, fetchedPatientRecords, targetPid, targetName]);

  if (!record) return null;

  const isCombined = reportMode === "combined";
  const isIntraoralOnly = reportMode === "intraoral";
  const isBiopsyOnly = reportMode === "biopsy";

  // Active clinical record driving header metadata, epi risk, and triage
  let activeRecordForMeta = null;
  if (isIntraoralOnly) {
    activeRecordForMeta = intraoralScan;
  } else if (isBiopsyOnly) {
    activeRecordForMeta = biopsyScan;
  } else {
    // Combined mode: strictly reflect real completed stages (Stage 2 definitive only if genuinely taken)
    if (intraoralScan && biopsyScan) {
      activeRecordForMeta = biopsyScan;
    } else {
      activeRecordForMeta = biopsyScan || intraoralScan;
    }
  }

  const overallTriage = activeRecordForMeta
    ? activeRecordForMeta.triage_recommendation
    : isIntraoralOnly
    ? "Stage 1 Not Taken"
    : "Stage 2 Not Taken";

  const epiRecord = activeRecordForMeta;

  let triageSubtitle = "";
  let combinedGuidanceText = activeRecordForMeta?.triage_rationale || "";

  if (isCombined) {
    if (intraoralScan && biopsyScan) {
      triageSubtitle = "Stage 2 Biopsy Confirmed + Stage 1 Screened";
      combinedGuidanceText = `Stage 1 Mouth Photo Screening indicated ${
        intraoralScan.prediction_label === "cancerous"
          ? "Suspicious / Malignant"
          : "Non-Cancerous"
      } (${getVisualPct(intraoralScan)}%), followed by Stage 2 Histopathology Biopsy Confirmation indicating ${
        biopsyScan.prediction_label === "cancerous"
          ? "Suspicious / Malignant"
          : "Non-Cancerous"
      } (${getVisualPct(biopsyScan)}%). ${biopsyScan.triage_rationale || ""}`;
    } else if (intraoralScan && !biopsyScan) {
      triageSubtitle = "Based on Stage 1 Screening Only (Biopsy Not Taken)";
    } else if (!intraoralScan && biopsyScan) {
      triageSubtitle = "Based on Stage 2 Biopsy Only (Intraoral Not Taken)";
    }
  }

  const headerSubtitle = isCombined
    ? intraoralScan && biopsyScan
      ? `Combined Report · ${intraoralScan.scan_id} + ${biopsyScan.scan_id}`
      : `Combined Patient Summary · Scan ${(intraoralScan || biopsyScan)?.scan_id}`
    : isIntraoralOnly
    ? intraoralScan
      ? `Scan ${intraoralScan.scan_id} · Stage 1: Clinical Mouth Photo Screening`
      : "Stage 1: Clinical Mouth Photo Screening (Not Taken)"
    : biopsyScan
    ? `Scan ${biopsyScan.scan_id} · Stage 2: Histopathology Biopsy Confirmation`
    : "Stage 2: Histopathology Biopsy Confirmation (Not Taken)";

  const handlePrint = () => {
    document.body.classList.add("printing-single-report");
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        window.print();
      });
    });
  };

  const handleDeleteActiveReport = async () => {
    if (deleting) return;
    if (!activeRecordForMeta && !isCombined) return;
    setDeleting(true);
    try {
      let res;
      if (isCombined) {
        res = await deletePatientRecords(
          record.patient_id,
          record.patient_name || ""
        );
      } else {
        const sid = activeRecordForMeta.scan_id || activeRecordForMeta._id;
        res = await deleteScanRecord(sid);
      }
      setTimeout(() => {
        onDeleted?.({
          mode: isCombined ? "patient" : "scan",
          scanId: activeRecordForMeta?.scan_id,
          patientId: normalizePid(record.patient_id),
          patientName: record.patient_name || "Anonymous Patient",
          registryInfo: res?.registry_info,
        });
        onClose?.();
        setDeleting(false);
      }, 400);
    } catch (err) {
      setDeleting(false);
      onNotify?.({
        title: "Delete Failed",
        description: err.message || "Could not remove report from database.",
        fuseColor: "#ef4444",
        duration: 4500,
      });
    }
  };

  return createPortal(
    <div
      className="report-print-portal print-only-container fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-2 sm:p-4 md:p-6"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose?.();
      }}
    >
      <div
        id="printable-patient-report"
        className="print-only-card flex max-h-[94dvh] w-full max-w-4xl flex-col overflow-hidden rounded-xl border border-slate-200 bg-white transform-gpu sm:max-h-[92vh] sm:rounded-2xl print:max-h-none print:overflow-visible"
        style={{ contain: "layout paint", transform: "translateZ(0)" }}
      >
        {/* Docked Report Header */}
        <div className="report-modal-header no-print shrink-0 border-b px-3.5 pb-3 pt-3.5 sm:px-5 sm:pt-4 print:hidden">
          {/* Row 1: Report Title (Left) + Close Button (Top-Right Corner) */}
          <div className="flex items-start justify-between gap-4">
            <div className="min-w-0">
              <h2 className="font-display text-[22px] font-bold leading-tight text-slate-900 sm:text-[24px]">
                Oncology Clinical Referral Report
              </h2>
              <p className="report-modal-subtitle font-num mt-0.5 text-[12.5px] font-medium">
                {headerSubtitle}
              </p>
            </div>

            <button
              type="button"
              onClick={onClose}
              aria-label="Close report"
              title="Close report (Esc)"
              className="report-close-btn flex h-9 w-9 shrink-0 cursor-pointer items-center justify-center rounded-xl transition-colors"
            >
              <X className="h-4 w-4" strokeWidth={2.25} />
            </button>
          </div>

          {/* Row 2: Stage Tabs (Left) + Print & Hold-to-Delete (Right) */}
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2.5">
            <div
              className="flex max-w-full items-center gap-1 overflow-x-auto rounded-xl border border-slate-200 bg-slate-50 p-1 text-xs font-semibold"
              role="tablist"
              aria-label="Report view mode"
            >
              <button
                type="button"
                role="tab"
                aria-selected={isIntraoralOnly}
                onClick={() => setReportMode("intraoral")}
                className={`rounded-lg px-2.5 py-1.5 transition ${
                  isIntraoralOnly
                    ? "bg-teal-600 text-white"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                Intraoral (Stage 1)
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={isBiopsyOnly}
                onClick={() => setReportMode("biopsy")}
                className={`rounded-lg px-2.5 py-1.5 transition ${
                  isBiopsyOnly
                    ? "bg-indigo-600 text-white"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                Biopsy (Stage 2)
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={isCombined}
                onClick={() => setReportMode("combined")}
                className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 transition ${
                  isCombined
                    ? "bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-900"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                <Layers className="h-3 w-3" />
                Combined (Stage 1 + Stage 2)
              </button>
            </div>

            <div className="flex shrink-0 items-center gap-2">
              <button
                type="button"
                onClick={handlePrint}
                className="inline-flex items-center gap-1.5 rounded-lg bg-teal-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-teal-700"
              >
                <Printer className="h-3.5 w-3.5" />
                Print / Save PDF
              </button>
              <HoldButton
                size="sm"
                radius={10}
                holdTime={2000}
                doneLabel="Deleted"
                backgroundColor="#27272a"
                fillColor="#dc3745"
                textColor="#f5f5f5"
                fillTextColor="#ffffff"
                disabled={deleting || (!activeRecordForMeta && !isCombined)}
                icon={<Trash2 className="h-3.5 w-3.5" />}
                doneIcon={<Check className="h-3.5 w-3.5" />}
                onTap={() =>
                  onNotify?.({
                    title: "Hold to Delete",
                    description:
                      "Press and hold for 2 seconds to permanently delete this report.",
                    fuseColor: "#f5a524",
                    duration: 3000,
                  })
                }
                onHold={handleDeleteActiveReport}
              >
                Hold to delete
              </HoldButton>
            </div>
          </div>
        </div>

        {/* Scrollable Report Body */}
        <div className="print-report-body flex-1 space-y-4 overflow-y-auto overscroll-contain p-3.5 sm:p-6 print:max-h-none print:overflow-visible">
          {/* Patient Header & Triage */}
          <div className="print-header-block flex flex-wrap items-start justify-between gap-3 border-b border-slate-200 pb-3">
            <div>
              <p className="text-xs font-bold uppercase tracking-wider text-teal-700">
                OralOncoAI Decision Support Summary
              </p>
              <h3 className="font-display mt-0.5 text-2xl font-bold text-slate-900">
                {record.patient_name || "Anonymous Patient"}{" "}
                <span className="font-num text-lg font-semibold text-slate-700">
                  ({record.patient_id})
                </span>
              </h3>
              <p className="font-num mt-0.5 text-xs font-medium text-slate-600">
                Generated{" "}
                {formatDateTime12((activeRecordForMeta || record).created_at || new Date())}
              </p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-right">
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-600">
                {isCombined ? "Combined Clinical Triage" : "Triage Assessment"}
              </p>
              <p className={`text-[15px] font-bold ${triageTextClass(overallTriage)}`}>
                {overallTriage}
              </p>
              {triageSubtitle && (
                <p className="font-num text-xs font-medium text-slate-600">
                  {triageSubtitle}
                </p>
              )}
            </div>
          </div>

          {/* Active View Mode Content */}
          {isIntraoralOnly &&
            (intraoralScan ? (
              <StageResultSection stageNum={1} stageRecord={intraoralScan} />
            ) : (
              <StageNotTakenCard stageNum={1} />
            ))}

          {isBiopsyOnly &&
            (biopsyScan ? (
              <StageResultSection stageNum={2} stageRecord={biopsyScan} />
            ) : (
              <StageNotTakenCard stageNum={2} />
            ))}

          {isCombined && (
            <>
              {intraoralScan ? (
                <StageResultSection stageNum={1} stageRecord={intraoralScan} />
              ) : (
                <StageNotTakenCard stageNum={1} inCombined />
              )}

              {biopsyScan ? (
                <StageResultSection stageNum={2} stageRecord={biopsyScan} />
              ) : (
                <StageNotTakenCard stageNum={2} inCombined />
              )}
            </>
          )}

          {/* Epidemiological Risk Assessment & Guidance (shown strictly for completed scan data) */}
          {epiRecord && (() => {
            const tierRaw = String(epiRecord.clinical_habit_risk_tier || "").toLowerCase();
            const riskPillClass =
              tierRaw === "high"
                ? "report-risk-pill--high bg-rose-50 text-rose-800 border border-rose-300 dark:bg-rose-950/60 dark:text-rose-200 dark:border-rose-500/50"
                : tierRaw === "moderate"
                ? "report-risk-pill--moderate bg-amber-50 text-amber-800 border border-amber-300 dark:bg-amber-950/60 dark:text-amber-200 dark:border-amber-500/50"
                : "report-risk-pill--low bg-emerald-50 text-emerald-800 border border-emerald-300 dark:bg-emerald-950/60 dark:text-emerald-200 dark:border-emerald-500/50";
            return (
              <div className="print-avoid-break print-section3-block space-y-3">
                <div className="report-risk-banner print-epi-summary flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-300 bg-slate-50 px-4 py-2.5 text-slate-900 dark:border-zinc-700 dark:bg-zinc-900/95 dark:text-zinc-100">
                  <div>
                    <p className="report-banner-title font-num text-[12px] font-bold uppercase tracking-wider text-slate-900 dark:text-slate-100">
                      {isCombined
                        ? "Section 3 · Epidemiological Risk Assessment (7 Factors)"
                        : "Epidemiological Risk Index (7 Factors)"}
                    </p>
                    <p className="report-banner-subtitle text-[12.5px] font-medium text-slate-600 dark:text-slate-300">
                      Point-weighted lifestyle & clinical exposure score (assistive triage factor).
                    </p>
                  </div>
                  <div className="flex items-center gap-2.5">
                    <span className="font-num">
                      <span className="report-risk-score text-[26px] font-bold leading-tight text-slate-900 dark:text-white">
                        {epiRecord.clinical_habit_risk_score}
                      </span>{" "}
                      <span className="report-risk-unit text-[13px] font-semibold text-slate-600 dark:text-slate-300">
                        / 100 pts
                      </span>
                    </span>
                    <span className={`report-risk-pill rounded-full px-2.5 py-0.5 text-xs font-semibold ${riskPillClass}`}>
                      {epiRecord.clinical_habit_risk_tier} Exposure
                    </span>
                  </div>
                </div>

                {Array.isArray(epiRecord.factor_attribution) && (
                  <div className="print-factor-card overflow-x-auto rounded-xl border border-slate-200 print:overflow-visible">
                    <div className="report-breakdown-header print-factor-header border-b border-slate-200 bg-slate-50 px-4 py-2 text-[11.5px] font-bold uppercase tracking-wider text-slate-700 dark:text-slate-200">
                      Epidemiological Risk Factor Breakdown
                    </div>
                    <table className="print-factor-table w-full min-w-[420px] text-left text-[13px] print:min-w-0">
                      <thead className="border-b border-slate-200 text-slate-700">
                        <tr>
                          <th className="px-4 py-1.5 font-semibold">Clinical Factor</th>
                          <th className="px-4 py-1.5 font-semibold">Patient Status</th>
                          <th className="px-4 py-1.5 text-right font-semibold">Risk Points</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {epiRecord.factor_attribution.map((f) => (
                          <tr key={f.key}>
                            <td className="px-4 py-1.5 font-medium text-slate-800">{f.label}</td>
                            <td className="font-num px-4 py-1.5 text-slate-700">
                              {f.key === "gender" && /^transgender$/i.test(String(f.detail || "").trim())
                                ? "Others"
                                : f.detail}
                            </td>
                            <td className="font-num px-4 py-1.5 text-right font-semibold text-slate-900">
                              {f.score} / {f.max_score}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}

                <div className="print-triage-box rounded-xl border border-teal-200 bg-teal-50/70 p-3.5">
                  <div className="flex items-start gap-2.5">
                    <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-teal-700" />
                    <div className="text-[13px] text-slate-800">
                      <p className="font-bold text-slate-900">
                        Clinical Triage Guidance: {overallTriage}
                      </p>
                      <p className="font-num mt-1 leading-relaxed">{combinedGuidanceText}</p>
                      <p className="mt-1 text-xs font-medium text-slate-600">
                        Assistive clinical research prototype; definitive OSCC diagnosis requires oral pathologist review.
                      </p>
                    </div>
                  </div>
                </div>
              </div>
            );
          })()}
        </div>
      </div>
    </div>,
    document.body
  );
}
