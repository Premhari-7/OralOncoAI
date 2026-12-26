/**
 * Canonicalize Patient ID (e.g. "pt -01", "pt-1", "PT-01" -> "PT-01").
 */
export function normalizePatientId(raw) {
  const cleaned = String(raw || "")
    .trim()
    .replace(/\s*-\s*/g, "-")
    .replace(/\s+/g, "-")
    .toUpperCase();
  if (!cleaned) return "";
  const match = cleaned.match(/^PT[-_ ]?(\d+)$/);
  if (match) {
    const num = Number(match[1]);
    return num < 100 ? `PT-${String(num).padStart(2, "0")}` : `PT-${num}`;
  }
  return cleaned;
}

/**
 * Trim and collapse internal whitespace in lowercase (e.g. "  Raj  Kumar " -> "raj kumar").
 */
export function normalizePatientName(raw) {
  return String(raw || "")
    .trim()
    .replace(/\s+/g, " ")
    .toLowerCase();
}
