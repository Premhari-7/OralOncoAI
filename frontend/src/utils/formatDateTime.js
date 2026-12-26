const pad = n => String(n).padStart(2, '0');

const to12Hour = (hour24, minute, second) => {
  const period = hour24 >= 12 ? 'PM' : 'AM';
  const hour12 = hour24 % 12 || 12;
  const secPart = second !== undefined ? `:${pad(second)}` : '';
  return `${pad(hour12)}:${pad(minute)}${secPart} ${period}`;
};

export function formatDateTime12(value) {
  if (value === null || value === undefined || value === '') return '';

  // Handle Date instances directly
  if (value instanceof Date && !Number.isNaN(value.getTime())) {
    const datePart = `${pad(value.getDate())}/${pad(value.getMonth() + 1)}/${value.getFullYear()}`;
    return `${datePart}, ${to12Hour(value.getHours(), value.getMinutes(), value.getSeconds())}`;
  }

  const raw = String(value).trim();
  if (!raw) return '';

  // Already contains AM/PM — just normalize uppercase spacing
  if (/\b(am|pm)\b/i.test(raw)) {
    return raw.replace(/\b(am|pm)\b/gi, m => m.toUpperCase());
  }

  // Match pre-formatted DD/MM/YYYY, HH:mm(:ss) strings
  const dmy = raw.match(/^(\d{1,2})\/(\d{1,2})\/(\d{4})[,\s]+(\d{1,2}):(\d{2})(?::(\d{2}))?$/);
  if (dmy) {
    const [, dd, mm, yyyy, hh, min, ss] = dmy;
    const h = Number(hh);
    const m = Number(min);
    const s = ss !== undefined ? Number(ss) : undefined;
    if (h >= 0 && h <= 23 && m >= 0 && m <= 59) {
      return `${pad(dd)}/${pad(mm)}/${yyyy}, ${to12Hour(h, m, s)}`;
    }
  }

  // Match ISO / SQL strings (space separator normalized cleanly)
  const normalized = /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}/.test(raw) ? raw.replace(' ', 'T') : raw;
  const parsed = new Date(normalized);
  if (!Number.isNaN(parsed.getTime())) {
    const datePart = `${pad(parsed.getDate())}/${pad(parsed.getMonth() + 1)}/${parsed.getFullYear()}`;
    return `${datePart}, ${to12Hour(parsed.getHours(), parsed.getMinutes(), parsed.getSeconds())}`;
  }

  return raw;
}

export function formatTime12(value) {
  const full = formatDateTime12(value);
  const commaIdx = full.indexOf(',');
  return commaIdx >= 0 ? full.slice(commaIdx + 1).trim() : full;
}
