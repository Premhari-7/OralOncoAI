const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

export class OodRejectionError extends Error {
  constructor(message, diagnostics) {
    super(message);
    this.name = "OodRejectionError";
    this.diagnostics = diagnostics || {};
  }
}

export class DuplicatePatientIdError extends Error {
  constructor(message, payload) {
    super(message);
    this.name = "DuplicatePatientIdError";
    this.payload = payload || {};
  }
}

export async function predictLesion(formData) {
  const response = await fetch(`${API_BASE}/api/predict`, {
    method: "POST",
    body: formData,
  });

  const payload = await response.json().catch(() => ({}));
  if (response.status === 409) {
    throw new DuplicatePatientIdError(
      payload.detail || "Patient ID already registered to another patient.",
      payload
    );
  }
  if (response.status === 422 && payload.error === "OOD_OR_QUALITY_REJECTED") {
    throw new OodRejectionError(
      payload.message || "Image rejected by Quality & OOD Gatekeeper.",
      payload.ood_diagnostics || payload
    );
  }
  if (response.status === 422) {
    throw new OodRejectionError(
      payload.message || "Image rejected by Quality & OOD Gatekeeper.",
      payload.ood_diagnostics || payload
    );
  }
  if (!response.ok) {
    throw new Error(payload.detail || payload.message || `Prediction failed (${response.status})`);
  }
  return payload;
}

export async function fetchHistory({ search = "", stage = "", limit = 100 } = {}) {
  const params = new URLSearchParams({ limit: String(limit) });
  if (search.trim()) params.set("search", search.trim());
  if (stage) params.set("stage", stage);

  const response = await fetch(`${API_BASE}/api/history?${params.toString()}`);
  if (!response.ok) {
    throw new Error(`Failed to fetch history (${response.status})`);
  }
  return response.json();
}

export async function fetchPatientTimeline(patientId) {
  const response = await fetch(
    `${API_BASE}/api/patient/${encodeURIComponent(patientId)}`
  );
  if (!response.ok) {
    throw new Error(`Failed to fetch patient timeline (${response.status})`);
  }
  return response.json();
}

export async function fetchPatientRegistryInfo() {
  const response = await fetch(`${API_BASE}/api/patients/registry-info`);
  if (!response.ok) {
    throw new Error(`Failed to fetch patient registry (${response.status})`);
  }
  return response.json();
}

export async function deleteScanRecord(scanId) {
  const response = await fetch(
    `${API_BASE}/api/records/${encodeURIComponent(scanId)}`,
    { method: "DELETE" }
  );
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || `Failed to delete scan (${response.status})`);
  }
  return payload;
}

export async function deletePatientRecords(patientId, patientName = "") {
  const params = new URLSearchParams();
  if (patientName && String(patientName).trim()) {
    params.set("patient_name", String(patientName).trim());
  }
  const qs = params.toString();
  const response = await fetch(
    `${API_BASE}/api/patients/${encodeURIComponent(patientId)}${qs ? `?${qs}` : ""}`,
    { method: "DELETE" }
  );
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || `Failed to delete patient records (${response.status})`);
  }
  return payload;
}

export async function fetchBenchmarks() {
  const response = await fetch(`${API_BASE}/api/benchmarks`);
  if (!response.ok) {
    throw new Error(`Failed to fetch benchmarks (${response.status})`);
  }
  return response.json();
}
