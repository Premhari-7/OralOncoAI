import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  FileText,
  Image as ImageIcon,
  ShieldAlert,
  UploadCloud,
  UserCheck,
  X,
} from "lucide-react";
import {
  DuplicatePatientIdError,
  OodRejectionError,
  fetchHistory,
  fetchPatientRegistryInfo,
  predictLesion,
} from "../api/client.js";
import ClinicalAttributionChart from "../components/ClinicalAttributionChart.jsx";
import FoldSend from "../components/FoldSend.jsx";
import GradCamSlider from "../components/GradCamSlider.jsx";
import PageGlassBanner from "../components/PageGlassBanner.jsx";
import ReferralReportModal from "../components/ReferralReportModal.jsx";
import SwipeToast from "../components/SwipeToast.jsx";
import {
  normalizePatientId,
  normalizePatientName,
} from "../utils/patientNormalize.js";

function extractRecordPid(r) {
  return normalizePatientId(r?.patient_id ?? r?.patientId ?? "");
}

function extractRecordName(r) {
  return String(r?.patient_name ?? r?.patientName ?? "")
    .trim()
    .replace(/\s+/g, " ");
}

const formatOodPopupMessage = (rawMessage = "", activeStage = "") => {
  const text = String(rawMessage || "").toLowerCase();

  if (/overexpos|glare|flash|saturated\s*white|bright/.test(text)) {
    return "Too much flash glare. Retake with softer light.";
  }
  if (/underexpos|too dark|low\s*bright|dim/.test(text)) {
    return "Image is too dark. Retake in better lighting.";
  }
  if (/blur|out of focus|laplacian|sharp/.test(text)) {
    return "Image is too blurry. Upload a clearer photo.";
  }
  if (/resolution|too small|dimension|pixel/.test(text)) {
    return "Image is too small. Upload a higher-res photo.";
  }
  if (/blank|solid|flat|uniform|low\s*contrast/.test(text)) {
    return "No clear detail found. Upload a valid image.";
  }
  if (/non[- ]?biopsy|histopath|stain|slide/.test(text)) {
    return "Invalid slide. Upload a biopsy tissue image.";
  }
  if (/non[- ]?oral|mouth|domain|ood|invalid|not\s*a/.test(text)) {
    return activeStage === "stage2_biopsy"
      ? "Invalid image. Upload a biopsy slide."
      : "Invalid image. Upload a clear mouth photo.";
  }

  // Fallback: remove technical stats in parentheses and keep only the first short clause
  const cleaned = String(rawMessage)
    .replace(/\([^)]*\)/g, "")
    .replace(/\s+/g, " ")
    .trim();
  const firstSentence =
    cleaned.split(/(?<=[.!?])\s+/)[0] || "Upload a clear, valid specimen image.";
  return firstSentence.length > 68
    ? `${firstSentence.slice(0, 65).trim()}...`
    : firstSentence;
};

function computeRegistryFallback(regVal, recordsList) {
  const map = {};
  const rev = [...recordsList].reverse();
  for (const r of rev) {
    const pid = extractRecordPid(r);
    const pname = extractRecordName(r);
    if (pid && pname) map[pid] = pname;
  }
  if (regVal?.patients && typeof regVal.patients === "object") {
    for (const [k, v] of Object.entries(regVal.patients)) {
      const pid = normalizePatientId(k);
      const pname = String(v || "").trim().replace(/\s+/g, " ");
      if (pid && pname) map[pid] = pname;
    }
  }

  let nextId = regVal?.next_suggested_id
    ? normalizePatientId(regVal.next_suggested_id)
    : "";
  if (!nextId) {
    let maxNum = -1;
    for (const pid of Object.keys(map)) {
      const m = pid.match(/^PT[-_ ]?(\d+)$/);
      if (m) {
        const n = Number(m[1]);
        if (n > maxNum) maxNum = n;
      }
    }
    if (maxNum >= 0) {
      const nxt = maxNum + 1;
      nextId = nxt < 100 ? `PT-${String(nxt).padStart(2, "0")}` : `PT-${nxt}`;
    } else {
      nextId = "PT-01";
    }
  }

  const lastId = regVal?.last_registered_id
    ? normalizePatientId(regVal.last_registered_id)
    : recordsList[0]
    ? extractRecordPid(recordsList[0])
    : null;
  const lastName = regVal?.last_registered_name
    ? String(regVal.last_registered_name).trim()
    : recordsList[0]
    ? extractRecordName(recordsList[0])
    : null;

  return {
    ownerMap: map,
    nextSuggestedId: nextId,
    lastRegisteredId: lastId,
    lastRegisteredName: lastName,
  };
}

export default function ScreeningPage({
  activeStage,
  onStageChange,
  patientForm,
  onPatientFormChange,
  isDark = false,
}) {
  const fileInputRef = useRef(null);
  const patientIdInputRef = useRef(null);
  const didInitialPrefillRef = useRef(false);
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const [oodError, setOodError] = useState(null);
  const [result, setResult] = useState(null);
  const [showReportModal, setShowReportModal] = useState(false);
  const [registryInfo, setRegistryInfo] = useState(null);
  const [cachedRecords, setCachedRecords] = useState([]);
  const [toast, setToast] = useState(null);

  const showDuplicateToast = useCallback(
    (enteredId, registeredName, nextId) => {
      setToast({
        id: Date.now(),
        title: "Patient ID Already Registered",
        description: `${enteredId} belongs to ${registeredName}. Suggested next ID: ${nextId}.`,
        actionLabel: `Use ${nextId}`,
        onAction: () => {
          onPatientFormChange((prev) => ({ ...prev, patient_id: nextId }));
        },
        background: "#1c1c1e",
        color: "#fafafa",
        fuseColor: "#ef4444",
        duration: 7500,
        closeButton: true,
        icon: <AlertTriangle className="h-4 w-4 text-rose-400" />,
      });
    },
    [onPatientFormChange]
  );

  const loadRegistryState = useCallback(async () => {
    const [regRes, histRes] = await Promise.allSettled([
      fetchPatientRegistryInfo(),
      fetchHistory({ limit: 500 }),
    ]);

    const regVal = regRes.status === "fulfilled" && regRes.value ? regRes.value : null;
    const recordsList =
      histRes.status === "fulfilled" && Array.isArray(histRes.value?.records)
        ? histRes.value.records
        : [];

    if (regVal) setRegistryInfo(regVal);
    if (histRes.status === "fulfilled") setCachedRecords(recordsList);

    const summary = computeRegistryFallback(regVal, recordsList);

    if (!didInitialPrefillRef.current && summary.nextSuggestedId) {
      didInitialPrefillRef.current = true;
      onPatientFormChange((prev) =>
        String(prev.patient_id || "").trim()
          ? prev
          : { ...prev, patient_id: summary.nextSuggestedId }
      );
    }
    return summary;
  }, [onPatientFormChange]);

  useEffect(() => {
    loadRegistryState();
  }, [loadRegistryState]);

  const {
    ownerMap: patientOwnerMap,
    lastRegisteredId,
    lastRegisteredName,
    nextSuggestedId,
  } = useMemo(
    () => computeRegistryFallback(registryInfo, cachedRecords),
    [registryInfo, cachedRecords]
  );

  const isStage2 = activeStage === "stage2_biopsy";

  const handleFilePicked = (file) => {
    if (!file) return;
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setOodError(null);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFilePicked(file);
  };

  const handleFieldChange = (field, value) => {
    onPatientFormChange((prev) => ({ ...prev, [field]: value }));
  };

  const handleToggleHabit = (field) => {
    onPatientFormChange((prev) => ({ ...prev, [field]: prev[field] ? 0 : 1 }));
  };

  const validateDiagnosisForm = () => {
    if (!selectedFile) {
      setToast({
        id: Date.now(),
        title: "Specimen Image Required",
        description: isStage2
          ? "Please upload an H&E histopathology biopsy slide before running diagnosis."
          : "Please upload a clinical mouth photo before running diagnosis.",
        background: "#1c1c1e",
        color: "#fafafa",
        fuseColor: "#ef4444",
        duration: 4500,
        closeButton: true,
        icon: <AlertTriangle className="h-4 w-4 text-rose-400" />,
      });
      return false;
    }

    const rawPid = String(patientForm.patient_id || "").trim();
    const rawName = String(patientForm.patient_name || "").trim();
    if (!rawPid || !rawName) {
      setToast({
        id: Date.now(),
        title: "Patient Details Required",
        description: "Please enter both Patient ID and Patient Name to continue.",
        background: "#1c1c1e",
        color: "#fafafa",
        fuseColor: "#f5a524",
        duration: 4500,
        closeButton: true,
        icon: <AlertTriangle className="h-4 w-4 text-amber-400" />,
      });
      if (!rawPid) requestAnimationFrame(() => patientIdInputRef.current?.focus());
      return false;
    }

    const enteredId = normalizePatientId(rawPid);
    const enteredNameNorm = normalizePatientName(rawName.replace(/\s+/g, " "));
    const existingOwner = patientOwnerMap[enteredId];
    if (existingOwner && normalizePatientName(existingOwner) !== enteredNameNorm) {
      showDuplicateToast(enteredId, existingOwner, nextSuggestedId);
      requestAnimationFrame(() => patientIdInputRef.current?.focus());
      return false;
    }

    setOodError(null);
    return true;
  };

  const runDiagnosisRequest = async () => {
    const rawPid = String(patientForm.patient_id || "").trim();
    const rawName = String(patientForm.patient_name || "").trim();
    const enteredId = normalizePatientId(rawPid);
    const enteredNameRaw = rawName.replace(/\s+/g, " ");

    const formData = new FormData();
    formData.append("file", selectedFile);
    formData.append("stage", activeStage);
    formData.append("patient_id", enteredId);
    formData.append("patient_name", enteredNameRaw);
    formData.append("age", String(patientForm.age));
    formData.append("gender", patientForm.gender);
    formData.append("tobacco_use", String(patientForm.tobacco_use));
    formData.append("betel_quid", String(patientForm.betel_quid));
    formData.append("smoking", String(patientForm.smoking));
    formData.append("alcohol", String(patientForm.alcohol));
    formData.append("lesion_duration_months", String(patientForm.lesion_duration_months));

    const data = await predictLesion(formData);
    setResult(data);

    // Auto-advance Patient ID to next_suggested_id and clear Patient Name so PT-01 is never reused accidentally
    const afterSummary = await loadRegistryState();
    const nextSeq = afterSummary.nextSuggestedId || nextSuggestedId;
    onPatientFormChange((prev) => ({
      ...prev,
      patient_id: nextSeq || prev.patient_id,
      patient_name: "",
    }));

    const stageLabel =
      data.stage === "stage2_biopsy" ? "Stage 2 Biopsy" : "Stage 1 Screening";
    const predLabel =
      data.prediction_label === "cancerous"
        ? "Malignant / OSCC"
        : "Non-Cancerous";
    const probabilityPct =
      data.visual_malignant_percent ??
      Number((Number(data.visual_malignant_probability || 0) * 100).toFixed(2));

    setToast({
      id: Date.now(),
      title: `Successfully Analyzed · ${stageLabel}`,
      description: `${data.patient_name} (${data.patient_id}) · ${predLabel} (${probabilityPct}%) · Next ID: ${nextSeq}`,
      background: "#1c1c1e",
      color: "#fafafa",
      fuseColor: "#10b981",
      duration: 5000,
      closeButton: true,
      icon: <CheckCircle2 className="h-4 w-4 text-emerald-400" />,
    });
  };

  const handleDiagnosisError = (err) => {
    setResult(null);
    const enteredId = normalizePatientId(String(patientForm.patient_id || "").trim());
    if (err instanceof DuplicatePatientIdError) {
      const p = err.payload || {};
      const blockedId = p.patient_id || enteredId;
      const owner = p.registered_name || "another patient";
      const nextId = p.next_suggested_id || nextSuggestedId;
      showDuplicateToast(blockedId, owner, nextId);
      requestAnimationFrame(() => patientIdInputRef.current?.focus());
      loadRegistryState();
    } else if (err instanceof OodRejectionError) {
      console.debug("[OOD Reject]", err.message);
      setOodError({ message: err.message, diagnostics: err.diagnostics });
      setToast({
        id: Date.now(),
        title: "Image Rejected",
        description: formatOodPopupMessage(err.message, activeStage),
        background: "#1c1c1e",
        color: "#f8fafc",
        fuseColor: "#ef4444",
        duration: 6000,
        closeButton: true,
        icon: <ShieldAlert className="h-4 w-4 text-rose-400" />,
      });
    } else {
      setToast({
        id: Date.now(),
        title: "Analysis Failed",
        description: err?.message || "Unexpected inference error.",
        background: "#1c1c1e",
        color: "#fafafa",
        fuseColor: "#ef4444",
        duration: 5000,
        closeButton: true,
        icon: <AlertTriangle className="h-4 w-4 text-rose-400" />,
      });
    }
  };

  const handleProceedToStage2 = () => {
    // Explicitly restore the just-completed Stage 1 patient's ID and name for Stage 2 biopsy confirmation
    if (result?.patient_id) {
      onPatientFormChange((prev) => ({
        ...prev,
        patient_id: normalizePatientId(result.patient_id),
        patient_name: result.patient_name || prev.patient_name,
      }));
    }
    setSelectedFile(null);
    setPreviewUrl("");
    setResult(null);
    setOodError(null);
    onStageChange("stage2_biopsy");
  };

  const habitControls = [
    { key: "betel_quid", label: "Betel Quid / Areca Nut" },
    { key: "tobacco_use", label: "Smokeless Tobacco" },
    { key: "smoking", label: "Cigarette / Bidi Smoking" },
    { key: "alcohol", label: "Regular Alcohol Use" },
  ];

  return (
    <div className="space-y-4 sm:space-y-6">
      <PageGlassBanner
        accent={isStage2 ? "indigo" : "teal"}
        isDark={isDark}
        badge={
          isStage2 ? (
            <>
              Active Pipeline · Stage <span className="font-num ml-1">2</span>&nbsp;Biopsy
            </>
          ) : (
            <>
              Active Pipeline · Stage <span className="font-num ml-1">1</span>&nbsp;Clinical
            </>
          )
        }
        title={
          isStage2 ? (
            <>
              Stage <span className="font-num">2</span>: Histopathology Biopsy Confirmation
            </>
          ) : (
            <>
              Stage <span className="font-num">1</span>: Clinical Mouth Photo Screening
            </>
          )
        }
        subtitle={
          isStage2
            ? "Applies LAB-space CLAHE (clip=1.2) and multi-resolution pure image-only DenseNet-201 (224px + 288px) histopathology scoring."
            : "Applies Gamma (1.05) + LAB CLAHE (clip=1.2) and pure image-only EfficientNetV2-S (300px, 2-View TTA) screening."
        }
      />

      {/* Main Input Grid */}
      <form onSubmit={(e) => e.preventDefault()} className="grid grid-cols-1 items-stretch gap-3.5 sm:gap-5 lg:grid-cols-12">
        {/* Left: Drag-and-Drop Image Upload */}
        <div className="min-w-0 flex flex-col rounded-2xl border border-slate-200 bg-white p-3.5 sm:p-5 shadow-sm lg:col-span-5">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-base font-semibold text-slate-900">
              <span className="font-num">1.</span> Specimen Image Upload
            </h3>
            {selectedFile && (
              <button
                type="button"
                onClick={() => {
                  setSelectedFile(null);
                  setPreviewUrl("");
                  setOodError(null);
                }}
                className="inline-flex items-center gap-1 text-[13px] font-medium text-slate-600 hover:text-rose-600"
              >
                <X className="h-3.5 w-3.5" /> Clear
              </button>
            )}
          </div>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            className={`flex flex-1 min-h-[200px] sm:min-h-[290px] cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-4 py-6 sm:px-6 sm:py-9 text-center transition ${isDragging
                ? "border-teal-500 bg-teal-50"
                : previewUrl
                  ? "border-slate-300 bg-slate-50"
                  : "border-slate-300 hover:border-teal-500 hover:bg-slate-50"
              }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => handleFilePicked(e.target.files?.[0])}
            />
            {previewUrl ? (
              <div className="space-y-3">
                <img
                  src={previewUrl}
                  alt="Upload preview"
                  className="mx-auto max-h-48 rounded-lg object-contain shadow-sm"
                />
                <p className="font-num text-[13px] font-medium text-slate-700">
                  {selectedFile?.name}
                </p>
              </div>
            ) : (
              <div className="space-y-2">
                <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-teal-50 text-teal-600">
                  <UploadCloud className="h-6 w-6" />
                </div>
                <p className="text-[15px] font-semibold text-slate-800">
                  Drop {isStage2 ? "H&E biopsy slide" : "clinical mouth photo"} here
                </p>
                <p className="mx-auto max-w-[300px] text-center text-[12.5px] font-medium leading-relaxed text-slate-600">
                  or click to browse PNG, JPG, JPEG · Protected by EfficientNetV2 OOD Guard
                </p>
              </div>
            )}
          </div>
        </div>

        {/* Right: Patient Info + 7-Factor Questionnaire */}
        <div className="min-w-0 flex flex-col rounded-2xl border border-slate-200 bg-white p-3.5 sm:p-5 shadow-sm lg:col-span-7">
          <div className="space-y-4 pb-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-base font-semibold text-slate-900">
                <span className="font-num">2.</span> Patient Identifiers & <span className="font-num">7</span> Epidemiological Risk Factors
              </h3>
              <span className="text-[13px] font-medium text-slate-600">
                Evaluated outside neural network
              </span>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="min-w-0">
                <label className="mb-1 block text-[13.5px] font-semibold text-slate-800">
                  Patient ID
                </label>
                <input
                  ref={patientIdInputRef}
                  type="text"
                  value={patientForm.patient_id}
                  onChange={(e) => handleFieldChange("patient_id", e.target.value)}
                  placeholder={nextSuggestedId}
                  className="font-num h-[44px] w-full rounded-lg border border-slate-300 px-3 text-[15px] font-medium uppercase text-slate-900 focus:border-teal-500 focus:outline-none focus:ring-1 focus:ring-teal-500"
                />
              </div>
              <div className="min-w-0">
                <label className="mb-1 block text-[13.5px] font-semibold text-slate-800">
                  Patient Name
                </label>
                <input
                  type="text"
                  value={patientForm.patient_name}
                  onChange={(e) => handleFieldChange("patient_name", e.target.value)}
                  placeholder="Full name"
                  className="h-[44px] w-full rounded-lg border border-slate-300 px-3 text-[15px] font-medium text-slate-900 focus:border-teal-500 focus:outline-none focus:ring-1 focus:ring-teal-500"
                />
              </div>
            </div>

            {/* Patient Registry Sequence Helper Bar */}
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-[13px] font-medium text-slate-700">
              <div className="flex flex-wrap items-center gap-1.5">
                <UserCheck className="h-4 w-4 shrink-0 text-teal-600" />
                <span>
                  Last Registered ID:{" "}
                  <strong className="font-num font-semibold text-slate-900">
                    {lastRegisteredId ? `${lastRegisteredId} (${lastRegisteredName || "Unknown"})` : "None yet"}
                  </strong>{" "}
                  · Next Sequence ID:{" "}
                  <strong className="font-num font-semibold text-teal-700">{nextSuggestedId}</strong>
                </span>
              </div>
              <button
                type="button"
                onClick={() => {
                  handleFieldChange("patient_id", nextSuggestedId);
                  setToast({
                    id: Date.now(),
                    title: `Sequence ID ${nextSuggestedId} Applied`,
                    description: "Ready for new patient registration.",
                    fuseColor: "#14b8a6",
                    duration: 4000,
                    icon: <UserCheck className="h-4 w-4 text-teal-400" />,
                  });
                }}
                className="font-num inline-flex items-center rounded-lg border border-teal-200 bg-white px-2.5 py-1 text-[12.5px] font-semibold text-teal-800 hover:bg-teal-50"
              >
                Use {nextSuggestedId}
              </button>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div>
                <label className="mb-1 block text-[13.5px] font-semibold text-slate-800">
                  Age (years)
                </label>
                <input
                  type="number"
                  min={1}
                  max={110}
                  value={patientForm.age}
                  onChange={(e) => handleFieldChange("age", Number(e.target.value))}
                  className="font-num h-[44px] w-full rounded-lg border border-slate-300 px-3 text-[15px] font-medium text-slate-900 focus:border-teal-500 focus:outline-none focus:ring-1 focus:ring-teal-500"
                />
              </div>
              <div>
                <label className="mb-1 block text-[13.5px] font-semibold text-slate-800">
                  Gender
                </label>
                <select
                  value={
                    /^transgender$/i.test(String(patientForm.gender || "").trim())
                      ? "Others"
                      : patientForm.gender
                  }
                  onChange={(e) => handleFieldChange("gender", e.target.value)}
                  className="h-[44px] w-full rounded-lg border border-slate-300 bg-white px-3 text-[15px] font-medium text-slate-900 focus:border-teal-500 focus:outline-none focus:ring-1 focus:ring-teal-500"
                >
                  <option value="Male">Male</option>
                  <option value="Female">Female</option>
                  <option value="Others">Others</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-[13.5px] font-semibold text-slate-800">
                  Lesion Duration (months)
                </label>
                <input
                  type="number"
                  min={0}
                  max={120}
                  step="0.5"
                  value={patientForm.lesion_duration_months}
                  onChange={(e) =>
                    handleFieldChange("lesion_duration_months", Number(e.target.value))
                  }
                  className="font-num h-[44px] w-full rounded-lg border border-slate-300 px-3 text-[15px] font-medium text-slate-900 focus:border-teal-500 focus:outline-none focus:ring-1 focus:ring-teal-500"
                />
              </div>
            </div>

            <div>
              <label className="mb-2 block text-[13.5px] font-semibold text-slate-800">
                Carcinogen & Lifestyle Exposures
              </label>
              <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                {habitControls.map((item) => {
                  const active = Boolean(patientForm[item.key]);
                  return (
                    <button
                      key={item.key}
                      type="button"
                      onClick={() => handleToggleHabit(item.key)}
                      className={`flex min-h-[44px] items-center justify-between gap-2 rounded-xl border px-3.5 py-2 text-left text-[13.5px] font-semibold transition ${active
                          ? "border-amber-400 bg-amber-50 text-amber-950"
                          : "border-slate-200 bg-slate-50 text-slate-800 hover:bg-slate-100"
                        }`}
                    >
                      <span>{item.label}</span>
                      <span
                        className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${active
                            ? "bg-amber-200 text-amber-950"
                            : "bg-slate-200 text-slate-700"
                          }`}
                      >
                        {active ? "YES" : "NO"}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          <div className="mt-auto flex flex-col gap-3 border-t border-slate-100 pt-4 sm:flex-row sm:items-center sm:justify-between">
            <p className="font-num min-w-0 text-[12px] font-medium leading-snug text-slate-600">
              Runs OOD Gatekeeper → {isStage2 ? "Single-View" : "2-View TTA"} → Grad-CAM++ → Epidemiological Risk Score
            </p>
            <div className="flex w-full justify-center sm:w-auto sm:justify-end shrink-0">
              <FoldSend
                onBeforeSend={() => validateDiagnosisForm()}
                onSend={() => runDiagnosisRequest()}
                onError={(err) => handleDiagnosisError(err)}
                label="Analyze Specimen"
                pendingLabel="Analyzing"
                successLabel="Analyzed"
                retryLabel="Try again"
                background={activeStage === "stage2_biopsy" ? "#4f46e5" : "#0d9488"}
                color="#fafafa"
                planeColor="#000000"
                successColor="#8cd8b6"
                errorColor="#f29b91"
                width={196}
                height={46}
                radius={12}
                foldDuration={480}
                flightDuration={570}
                resetDelay={1700}
                disabled={false}
              />
            </div>
          </div>
        </div>
      </form>

      {/* OOD / Invalid Image Security Alert Card (HTTP 422) */}
      {oodError && (
        <div
          role="alert"
          className="rounded-2xl border-2 border-rose-300 bg-rose-50 p-5 shadow-sm"
        >
          <div className="flex items-start gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-rose-600 text-white">
              <ShieldAlert className="h-5 w-5" />
            </div>
            <div className="flex-1 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-[15px] font-bold text-rose-900">
                  OOD / Invalid Image Security Alert — Upload Rejected (HTTP 422)
                </h3>
                <span className="font-num rounded-full bg-rose-200 px-2.5 py-0.5 text-xs font-bold text-rose-900">
                  {oodError.diagnostics?.reason || "OUT_OF_DISTRIBUTION"}
                </span>
              </div>
              <p className="text-[13px] leading-relaxed text-rose-800">
                {oodError.message}
              </p>
              <div className="grid gap-2 pt-1 text-xs sm:grid-cols-4">
                <div className="rounded-lg bg-white/80 px-3 py-2 ring-1 ring-rose-200">
                  <span className="block text-xs font-semibold uppercase text-slate-600">
                    Cosine Similarity
                  </span>
                  <span className="font-num text-sm font-bold text-rose-700">
                    {oodError.diagnostics?.cosine_similarity ?? "N/A"}
                  </span>
                </div>
                <div className="rounded-lg bg-white/80 px-3 py-2 ring-1 ring-rose-200">
                  <span className="block text-xs font-semibold uppercase text-slate-600">
                    Stage Threshold
                  </span>
                  <span className="font-num text-sm font-bold text-slate-900">
                    {oodError.diagnostics?.threshold ?? "N/A"}
                  </span>
                </div>
                <div className="rounded-lg bg-white/80 px-3 py-2 ring-1 ring-rose-200">
                  <span className="block text-xs font-semibold uppercase text-slate-600">
                    Laplacian Blur
                  </span>
                  <span className="font-num text-sm font-bold text-slate-900">
                    {oodError.diagnostics?.blur_score ?? "N/A"}
                  </span>
                </div>
                <div className="rounded-lg bg-white/80 px-3 py-2 ring-1 ring-rose-200">
                  <span className="block text-xs font-semibold uppercase text-slate-600">
                    Flash Glare
                  </span>
                  <span className="font-num text-sm font-bold text-slate-900">
                    {oodError.diagnostics?.glare_percent ?? 0}%
                  </span>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Dual-Panel Diagnosis View */}
      {result && (
        <div className="space-y-4 sm:space-y-6">
          {/* Combined Triage Banner + Action Buttons */}
          <div className="flex flex-col gap-4 rounded-2xl border border-slate-200 bg-white p-3.5 sm:p-5 shadow-sm md:flex-row md:items-center md:justify-between">
            <div className="flex items-start gap-3">
              <div
                className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-xl ${result.triage_recommendation === "High Malignant Risk"
                    ? "bg-rose-100 text-rose-700"
                    : result.triage_recommendation === "Moderate Dysplasia Risk"
                      ? "bg-amber-100 text-amber-700"
                      : "bg-emerald-100 text-emerald-700"
                  }`}
              >
                {result.triage_recommendation === "Low Risk" ? (
                  <CheckCircle2 className="h-6 w-6" />
                ) : (
                  <AlertTriangle className="h-6 w-6" />
                )}
              </div>
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <h3 className="text-lg font-bold text-slate-900">
                    {result.triage_recommendation}
                  </h3>
                  <span className="font-num rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-semibold text-slate-700">
                    Scan {result.scan_id}
                  </span>
                  <span className="font-num rounded-full bg-teal-50 px-2.5 py-0.5 text-xs font-semibold text-teal-800">
                    OOD Cosine Sim: {result.ood_diagnostics?.cosine_similarity}
                  </span>
                </div>
                <p className="mt-1 text-[13px] font-medium text-slate-700">{result.triage_rationale}</p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              {result.stage === "stage1_clinical" && (
                <button
                  type="button"
                  onClick={handleProceedToStage2}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-[13px] font-semibold text-white shadow-sm hover:bg-indigo-700"
                >
                  Proceed to Stage 2 Biopsy Confirmation (Same Patient)
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              )}
              <button
                type="button"
                onClick={() => setShowReportModal(true)}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-4 py-2 text-[13px] font-semibold text-slate-800 shadow-sm hover:bg-slate-50"
              >
                <FileText className="h-3.5 w-3.5" />
                Export Referral Report
              </button>
            </div>
          </div>

          {/* Dual-Panel Diagnosis Cards */}
          <div className="grid grid-cols-1 gap-4 sm:gap-6 lg:grid-cols-2">
            {/* Card 1: Pure Visual AI Diagnosis */}
            <div className="min-w-0 space-y-5 rounded-2xl border border-slate-200 bg-white p-3.5 sm:p-5 shadow-sm">
              <div className="flex items-start justify-between gap-2 border-b border-slate-100 pb-3">
                <div>
                  <span className="font-num text-xs font-bold uppercase tracking-wider text-teal-700">
                    Card 1 · Pure Visual AI Diagnosis ({String(result.tta_mode || "single").toUpperCase()} TTA)
                  </span>
                  <h3 className="text-base font-semibold text-slate-900">
                    {result.architecture_summary || "Pure Image-Only Classifier"} + Grad-CAM++
                  </h3>
                  <p className="font-num text-xs font-medium text-slate-600">
                    Operating threshold: {((Number(result.threshold_used ?? 0.5)) * 100).toFixed(0)}% · Temp T={result.temperature ?? 1.0}
                  </p>
                </div>
                <span
                  className={`rounded-full px-3 py-1 text-xs font-semibold ${result.prediction_label === "cancerous"
                      ? "bg-rose-100 text-rose-800"
                      : "bg-emerald-100 text-emerald-800"
                    }`}
                >
                  {result.prediction_label === "cancerous"
                    ? "Malignant / OSCC"
                    : "Non-Cancerous"}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div className="rounded-xl bg-slate-50 p-3.5 ring-1 ring-slate-200">
                  <p className="text-xs font-semibold text-slate-600">
                    Visual Malignancy Probability
                  </p>
                  <p className="font-num mt-1 text-3xl font-bold text-slate-900">
                    {result.visual_malignant_percent}%
                  </p>
                </div>
                <div className="rounded-xl bg-slate-50 p-3.5 ring-1 ring-slate-200">
                  <p className="text-xs font-semibold text-slate-600">
                    Multi-View Prediction Spread
                  </p>
                  <p className="font-num mt-1 text-3xl font-bold text-slate-900">
                    ±{result.multi_view_spread_percent}%
                  </p>
                </div>
              </div>

              {result.view_probabilities && (
                <div>
                  <p className="mb-1.5 text-xs font-semibold uppercase tracking-wider text-slate-600">
                    Multi-View Augmentation Scores ({Object.keys(result.view_probabilities).length}-View)
                  </p>
                  <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-3">
                    {Object.entries(result.view_probabilities).map(([k, v]) => (
                      <div
                        key={k}
                        className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5"
                      >
                        <span className="block truncate text-xs font-medium capitalize text-slate-600">
                          {k.replace(/_/g, " ")}
                        </span>
                        <span className="font-num text-sm font-bold text-slate-900">
                          {(Number(v) * 100).toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {result.original_image_b64 && result.gradcam_image_b64 && (
                <GradCamSlider
                  originalB64={result.original_image_b64}
                  gradcamB64={result.gradcam_image_b64}
                  stageLabel={result.stage === "stage2_biopsy" ? "Biopsy" : "Mouth Photo"}
                  targetLayer={result.target_layer}
                />
              )}
            </div>

            {/* Card 2: Epidemiological Clinical Risk Assessment */}
            <div className="min-w-0 flex flex-col justify-between space-y-5 rounded-2xl border border-slate-200 bg-white p-3.5 sm:p-5 shadow-sm">
              <div>
                <div className="flex items-start justify-between gap-2 border-b border-slate-100 pb-3">
                  <div>
                    <span className="text-xs font-bold uppercase tracking-wider text-amber-700">
                      Card 2 · Epidemiological Habit Risk Engine
                    </span>
                    <h3 className="text-base font-semibold text-slate-900">
                      7-Factor Patient Risk Attribution
                    </h3>
                  </div>
                  <span
                    className={`rounded-full px-3 py-1 text-xs font-semibold ${result.clinical_habit_risk_tier === "High"
                        ? "bg-rose-100 text-rose-800"
                        : result.clinical_habit_risk_tier === "Moderate"
                          ? "bg-amber-100 text-amber-800"
                          : "bg-emerald-100 text-emerald-800"
                      }`}
                  >
                    {result.clinical_habit_risk_tier} Habit Risk
                  </span>
                </div>

                <div className="mt-4 flex items-center justify-between gap-3 rounded-xl bg-amber-50/70 p-4 ring-1 ring-amber-200">
                  <div>
                    <p className="text-[13px] font-semibold text-amber-950">
                      Non-Validated Epidemiological Risk Index
                    </p>
                    <p className="mt-0.5 text-xs font-medium text-amber-900">
                      Point index (0–100 pts) outside PyTorch weights — not a validated cancer probability
                    </p>
                  </div>
                  <span className="font-num whitespace-nowrap text-2xl font-bold text-amber-950">
                    {result.clinical_habit_risk_score} <span className="text-sm font-semibold text-amber-800">/ 100 pts</span>
                  </span>
                </div>

                <div className="mt-4">
                  <ClinicalAttributionChart attribution={result.factor_attribution} isDark={isDark} />
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-[13px] text-slate-700">
                <div className="flex items-center gap-2 font-semibold text-slate-900">
                  <ImageIcon className="h-4 w-4 text-teal-600" />
                  Why Keep Visual AI & Habit Risk Separate?
                </div>
                <p className="mt-1 leading-relaxed text-slate-700">
                  Decoupling prevents synthetic clinical correlation leakage from inflating visual classifier metrics, ensuring visual probability comes strictly from lesion morphology while clinical risk adds transparent epidemiological context.
                </p>
              </div>
            </div>
          </div>
        </div>
      )}

      {showReportModal && (
        <ReferralReportModal
          record={result}
          allRecords={cachedRecords}
          onClose={() => setShowReportModal(false)}
          onNotify={(payload) =>
            setToast({
              id: Date.now(),
              background: "#1c1c1e",
              color: "#fafafa",
              duration: 4500,
              closeButton: true,
              ...payload,
            })
          }
          onDeleted={async (meta) => {
            setResult(null);
            const refreshed = await loadRegistryState();
            const nextId =
              meta.registryInfo?.next_suggested_id || refreshed.nextSuggestedId;
            onPatientFormChange((prev) => ({
              ...prev,
              patient_id: nextId || prev.patient_id,
              patient_name: "",
            }));
            setToast({
              id: Date.now(),
              title: "Report Deleted",
              description: `${meta.patientName} (${meta.patientId}) removed from records.`,
              background: "#1c1c1e",
              color: "#fafafa",
              fuseColor: "#dc3745",
              duration: 4500,
              closeButton: true,
            });
          }}
        />
      )}

      {toast && (
        <SwipeToast
          key={toast.id}
          title={toast.title}
          description={toast.description}
          icon={toast.icon}
          actionLabel={toast.actionLabel || ""}
          onAction={toast.onAction}
          background={toast.background || "#1c1c1e"}
          color={toast.color || "#fafafa"}
          fuseColor={toast.fuseColor}
          duration={toast.duration ?? 5000}
          closeButton={toast.closeButton ?? true}
          open={Boolean(toast)}
          onClose={() => setToast(null)}
        />
      )}
    </div>
  );
}
