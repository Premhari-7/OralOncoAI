import React, { useCallback, useEffect, useRef, useState } from "react";
import { Check, Clock, FileText, RefreshCw, Search, Trash2, UserCheck, X } from "lucide-react";
import {
  deleteScanRecord,
  fetchHistory,
  fetchPatientTimeline,
} from "../api/client.js";
import HoldButton from "../components/HoldButton.jsx";
import PageGlassBanner from "../components/PageGlassBanner.jsx";
import ReferralReportModal from "../components/ReferralReportModal.jsx";
import SwipeToast from "../components/SwipeToast.jsx";
import { formatDateTime12 } from "../utils/formatDateTime.js";
import {
  normalizePatientId,
  normalizePatientName,
} from "../utils/patientNormalize.js";

export default function HistoryPage({ onRegistryChange, isDark = false }) {
  const [records, setRecords] = useState([]);
  const [storageMode, setStorageMode] = useState("local_json");
  const [search, setSearch] = useState("");
  const [stageFilter, setStageFilter] = useState("");
  const [loading, setLoading] = useState(true);
  const [selectedPatientId, setSelectedPatientId] = useState("");
  const [timeline, setTimeline] = useState([]);
  const [reportRecord, setReportRecord] = useState(null);
  const [toast, setToast] = useState(null);

  const showToast = useCallback((payload) => {
    setToast({
      id: Date.now(),
      background: "#1c1c1e",
      color: "#fafafa",
      duration: 4500,
      closeButton: true,
      ...payload,
    });
  }, []);

  const isInitialMountRef = useRef(true);
  const prevStageRef = useRef(stageFilter);
  const reqSeqRef = useRef(0);

  const loadHistory = useCallback(async (q = "", st = "") => {
    const seq = ++reqSeqRef.current;
    setLoading(true);
    try {
      const res = await fetchHistory({ search: q, stage: st, limit: 100 });
      if (seq !== reqSeqRef.current) return;
      setRecords(res.records || []);
      setStorageMode(res.storage_mode || "local_json");
    } catch {
      if (seq !== reqSeqRef.current) return;
      setRecords([]);
    } finally {
      if (seq === reqSeqRef.current) setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (isInitialMountRef.current) {
      isInitialMountRef.current = false;
      loadHistory(search, stageFilter);
      return undefined;
    }
    if (prevStageRef.current !== stageFilter || search === "") {
      prevStageRef.current = stageFilter;
      loadHistory(search, stageFilter);
      return undefined;
    }
    const timerId = setTimeout(() => {
      loadHistory(search, stageFilter);
    }, 250);
    return () => clearTimeout(timerId);
  }, [search, stageFilter, loadHistory]);

  const hasActiveSearch = search.trim().length > 0;
  const hasActiveStageFilter = stageFilter !== "";

  const handleResetFilters = () => {
    setSearch("");
    setStageFilter("");
  };

  const handleInspectPatient = async (pid) => {
    setSelectedPatientId(pid);
    try {
      const res = await fetchPatientTimeline(pid);
      setTimeline(res.timeline || []);
    } catch {
      setTimeline([]);
    }
  };

  const applyDeletedToState = useCallback(
    (meta) => {
      if (meta.mode === "patient") {
        const targetPid = normalizePatientId(meta.patientId);
        const targetName = normalizePatientName(meta.patientName);
        const keepFn = (r) =>
          !(
            normalizePatientId(r.patient_id) === targetPid &&
            normalizePatientName(r.patient_name) === targetName
          );
        setRecords((prev) => prev.filter(keepFn));
        setTimeline((prev) => prev.filter(keepFn));
      } else {
        setRecords((prev) => prev.filter((r) => r.scan_id !== meta.scanId));
        setTimeline((prev) => prev.filter((r) => r.scan_id !== meta.scanId));
      }
      onRegistryChange?.(meta.registryInfo);
      showToast({
        title: "Report Deleted",
        description: `${meta.patientName} (${meta.patientId}) removed from records.`,
        fuseColor: "#dc3745",
      });
    },
    [onRegistryChange, showToast]
  );

  const handleDeleteRow = async (rec) => {
    try {
      const res = await deleteScanRecord(rec.scan_id || rec._id);
      setTimeout(() => {
        applyDeletedToState({
          mode: "scan",
          scanId: rec.scan_id,
          patientId: normalizePatientId(rec.patient_id),
          patientName: rec.patient_name || "Anonymous Patient",
          registryInfo: res?.registry_info,
        });
      }, 400);
    } catch (err) {
      showToast({
        title: "Delete Failed",
        description: err.message || "Could not remove scan record.",
        fuseColor: "#ef4444",
      });
    }
  };

  return (
    <div className="space-y-4 sm:space-y-6">
      <PageGlassBanner
        accent="blue"
        isDark={isDark}
        badge={<>Clinical Registry · Patient Records</>}
        title="Patient Screening & Biopsy History"
        subtitle={
          <>
            Storage backend:{" "}
            <span className="font-semibold text-slate-900 dark:text-white">{storageMode}</span> · Click any Patient ID to view Stage <span className="font-num">1</span> → Stage <span className="font-num">2</span> progression
          </>
        }
        rightSlot={
          <span className="font-num inline-flex items-center rounded-full bg-white/85 px-3 py-1 text-[12.5px] font-semibold text-blue-900 ring-1 ring-blue-300 dark:bg-zinc-900/80 dark:text-blue-200 dark:ring-blue-400/40">
            {records.length} {records.length === 1 ? "Record" : "Records"}
          </span>
        }
      />

      {/* Search & Stage Filter Toolbar */}
      <div className="rounded-2xl border border-slate-200 bg-white p-3.5 sm:p-4 shadow-sm">
        <div className="flex w-full flex-col gap-2.5 sm:flex-row sm:flex-wrap sm:items-center">
          <div className="relative w-full sm:flex-1 sm:min-w-[220px] sm:max-w-[360px]">
            <Search
              aria-hidden="true"
              className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-500 dark:text-slate-400"
            />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search ID, name, or scan..."
              aria-label="Search patient records"
              title="Search by Patient ID, name, or scan details"
              className="records-search-input font-num h-[40px] w-full rounded-full border pl-10 pr-9 text-[13.5px] font-medium text-ellipsis transition-colors focus:outline-none focus:ring-2 focus:ring-teal-500/40"
            />
            {search && (
              <button
                type="button"
                onClick={() => setSearch("")}
                aria-label="Clear search"
                title="Clear search"
                className="absolute right-2.5 top-1/2 flex h-6 w-6 -translate-y-1/2 cursor-pointer items-center justify-center rounded-full text-slate-500 transition-colors hover:bg-slate-200/70 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-slate-700/80 dark:hover:text-white"
              >
                <X className="h-3.5 w-3.5" strokeWidth={2.25} />
              </button>
            )}
          </div>
          <select
            value={stageFilter}
            onChange={(e) => setStageFilter(e.target.value)}
            aria-label="Filter by screening stage"
            className="h-[40px] w-full sm:w-auto rounded-xl border border-slate-300 bg-white px-3 text-[13.5px] font-medium text-slate-900 focus:border-teal-500 focus:outline-none"
          >
            <option value="">All Stages</option>
            <option value="stage1_clinical">Stage 1: Clinical Mouth</option>
            <option value="stage2_biopsy">Stage 2: Histopathology Biopsy</option>
          </select>
          <div className="flex items-center gap-2">
            {(hasActiveSearch || hasActiveStageFilter) && (
              <button
                type="button"
                onClick={handleResetFilters}
                className="h-[40px] flex-1 sm:flex-none shrink-0 cursor-pointer whitespace-nowrap rounded-full border border-slate-300 px-3.5 text-[13px] font-semibold text-slate-700 transition-colors hover:bg-slate-100 dark:border-zinc-700 dark:text-zinc-200 dark:hover:bg-zinc-800"
              >
                Reset
              </button>
            )}
            <button
              type="button"
              onClick={() => loadHistory(search, stageFilter)}
              disabled={loading}
              aria-label="Refresh patient records"
              title="Refresh records"
              className="inline-flex h-[40px] w-[40px] shrink-0 cursor-pointer items-center justify-center rounded-full border border-slate-300 text-slate-700 transition-colors hover:bg-slate-100 disabled:cursor-default disabled:opacity-50 dark:border-zinc-700 dark:text-zinc-200 dark:hover:bg-zinc-800"
            >
              <RefreshCw className={`h-4 w-4 ${loading ? "animate-spin" : ""}`} />
            </button>
          </div>
        </div>
      </div>

      {/* Longitudinal Stage 1 -> Stage 2 Timeline */}
      {selectedPatientId && (
        <div className="rounded-2xl border border-indigo-200 bg-indigo-50/50 p-5 shadow-sm">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <UserCheck className="h-4 w-4 text-indigo-700" />
              <h3 className="font-num text-base font-semibold text-slate-900">
                Longitudinal Progression Timeline · {selectedPatientId}
              </h3>
            </div>
            <button
              type="button"
              onClick={() => setSelectedPatientId("")}
              className="text-[13px] font-semibold text-slate-600 hover:text-slate-900"
            >
              Close Timeline
            </button>
          </div>
          {timeline.length === 0 ? (
            <p className="text-[13px] text-slate-600">No timeline entries found.</p>
          ) : (
            <div className="grid gap-3 md:grid-cols-2 lg:grid-cols-3">
              {timeline.map((item, idx) => (
                <div
                  key={item.scan_id || idx}
                  className="rounded-xl border border-indigo-200 bg-white p-4 shadow-sm"
                >
                  <div className="font-num flex items-center justify-between text-xs text-slate-600">
                    <span className="font-semibold text-indigo-700">
                      Step {idx + 1} · {item.stage === "stage2_biopsy" ? "Stage 2 Biopsy" : "Stage 1 Mouth"}
                    </span>
                    <span>{item.created_at ? formatDateTime12(item.created_at) : "—"}</span>
                  </div>
                  <p className="font-num mt-1.5 text-[15px] font-bold text-slate-900">
                    Visual AI: {item.visual_malignant_percent}% ({item.prediction_label})
                  </p>
                  <p className="font-num mt-0.5 text-[13px] font-medium text-slate-700">
                    Epi Risk Index: {item.clinical_habit_risk_score} / 100 pts · {item.triage_recommendation}
                  </p>
                  <button
                    type="button"
                    onClick={() => setReportRecord(item)}
                    className="mt-3 inline-flex items-center gap-1 text-[13px] font-semibold text-teal-700 hover:text-teal-900"
                  >
                    <FileText className="h-3.5 w-3.5" /> View Referral Report
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* History Table */}
      <div className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
        {loading ? (
          <div className="p-10 text-center text-sm font-medium text-slate-600">
            Loading patient scans...
          </div>
        ) : records.length === 0 ? (
          <div className="p-10 text-center text-sm font-medium text-slate-600">
            No scans recorded yet. Run a Stage 1 or Stage 2 diagnosis to populate patient records.
          </div>
        ) : (
          <div className="w-full overflow-x-auto">
            <table className="w-full min-w-[680px] text-left text-[13.5px]">
              <thead className="border-b border-slate-200 bg-slate-50 text-slate-700">
                <tr>
                  <th className="whitespace-nowrap px-4 py-3 font-semibold">Patient</th>
                  <th className="whitespace-nowrap px-4 py-3 font-semibold">Stage</th>
                  <th className="whitespace-nowrap px-4 py-3 font-semibold">Visual AI Score</th>
                  <th className="whitespace-nowrap px-4 py-3 font-semibold">Epi Risk Index</th>
                  <th className="whitespace-nowrap px-4 py-3 font-semibold">Triage</th>
                  <th className="whitespace-nowrap px-4 py-3 font-semibold">Date</th>
                  <th className="whitespace-nowrap px-4 py-3 text-right font-semibold">Report</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {records.map((rec) => (
                  <tr key={rec.scan_id} className="hover:bg-slate-50">
                    <td className="whitespace-nowrap px-4 py-3">
                      <button
                        type="button"
                        onClick={() => handleInspectPatient(rec.patient_id)}
                        className="font-num text-left font-bold text-teal-700 hover:underline"
                      >
                        {rec.patient_id}
                      </button>
                      <div className="text-[13px] font-medium text-slate-700">{rec.patient_name}</div>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3">
                      <span
                        className={`font-num inline-block rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                          rec.stage === "stage2_biopsy"
                            ? "bg-indigo-50 text-indigo-700"
                            : "bg-teal-50 text-teal-700"
                        }`}
                      >
                        {rec.stage === "stage2_biopsy" ? "Stage 2 Biopsy" : "Stage 1 Mouth"}
                      </span>
                    </td>
                    <td className="font-num whitespace-nowrap px-4 py-3 font-bold text-slate-900">
                      {rec.visual_malignant_percent}%{" "}
                      <span className="font-medium text-slate-600">
                        (±{rec.multi_view_spread_percent}%)
                      </span>
                    </td>
                    <td className="font-num whitespace-nowrap px-4 py-3 font-semibold text-slate-800">
                      {rec.clinical_habit_risk_score} / 100 pts
                    </td>
                    <td className="whitespace-nowrap px-4 py-3">
                      <span
                        className={`inline-block rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                          rec.triage_recommendation === "High Malignant Risk"
                            ? "bg-rose-50 text-rose-700"
                            : rec.triage_recommendation === "Moderate Dysplasia Risk"
                            ? "bg-amber-50 text-amber-700"
                            : "bg-emerald-50 text-emerald-700"
                        }`}
                      >
                        {rec.triage_recommendation}
                      </span>
                    </td>
                    <td className="font-num whitespace-nowrap px-4 py-3 text-[13px] font-medium text-slate-600">
                      <span className="inline-flex items-center gap-1">
                        <Clock className="h-3.5 w-3.5" />
                        {rec.created_at
                          ? formatDateTime12(rec.created_at)
                          : "—"}
                      </span>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 text-right">
                      <div className="inline-flex flex-nowrap items-center justify-end gap-2">
                        <button
                          type="button"
                          onClick={() => setReportRecord(rec)}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-300 px-3 py-1.5 text-[13px] font-semibold text-slate-800 hover:bg-slate-100"
                        >
                          <FileText className="h-3.5 w-3.5" /> Report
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
                          icon={<Trash2 className="h-3.5 w-3.5" />}
                          doneIcon={<Check className="h-3.5 w-3.5" />}
                          onTap={() =>
                            showToast({
                              title: "Hold to Delete",
                              description:
                                "Press and hold for 2 seconds to permanently delete this report.",
                              fuseColor: "#f5a524",
                              duration: 3000,
                            })
                          }
                          onHold={() => handleDeleteRow(rec)}
                        >
                          Hold to delete
                        </HoldButton>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {reportRecord && (
        <ReferralReportModal
          record={reportRecord}
          allRecords={records}
          onClose={() => setReportRecord(null)}
          onNotify={showToast}
          onDeleted={applyDeletedToState}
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
          duration={toast.duration ?? 4500}
          closeButton={toast.closeButton ?? true}
          open={Boolean(toast)}
          onClose={() => setToast(null)}
        />
      )}
    </div>
  );
}
