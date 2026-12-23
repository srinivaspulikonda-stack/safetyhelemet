import axios from 'axios';

export const TOKEN_STORAGE_KEY = 'shdms_access_token';

const RAW_BASE = (import.meta.env.VITE_API_BASE_URL || '').trim().replace(/\/+$/, '');
export const API_ORIGIN = RAW_BASE;
export const API_BASE_URL = `${RAW_BASE}/api`;

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000,
});

api.interceptors.request.use((config) => {
  const token = localStorage.getItem(TOKEN_STORAGE_KEY);
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

api.interceptors.response.use(
  (response) => response,
  (error) => Promise.reject(error)
);

export function resolveApiUrl(path) {
  if (!path) return '';
  if (path.startsWith('http://') || path.startsWith('https://')) return path;
  return `${RAW_BASE}${path.startsWith('/') ? path : `/${path}`}`;
}

export function extractApiError(error, fallback = 'An unexpected error occurred.') {
  const detail = error?.response?.data?.detail;
  if (!detail) {
    if (error?.code === 'ECONNABORTED') {
      return 'Request timed out. For large videos, try increasing the frame skip setting.';
    }
    if (error?.message === 'Network Error') {
      return 'Cannot reach the backend server. Ensure FastAPI is running on port 8000.';
    }
    return error?.message || fallback;
  }
  if (typeof detail === 'string') return detail;
  if (typeof detail === 'object' && detail.message) return detail.message;
  if (Array.isArray(detail)) {
    return detail.map((item) => item.msg || JSON.stringify(item)).join('; ');
  }
  return fallback;
}

export async function fetchProtectedBlob(path) {
  const url = resolveApiUrl(path);
  const token = localStorage.getItem(TOKEN_STORAGE_KEY);
  const response = await fetch(url, {
    headers: token ? { Authorization: `Bearer ${token}` } : {},
  });
  if (!response.ok) {
    throw new Error(`Failed to fetch media (${response.status})`);
  }
  return response.blob();
}

export async function downloadProtectedFile(path, filename) {
  const sep = path.includes('?') ? '&' : '?';
  const blob = await fetchProtectedBlob(`${path}${sep}download=true`);
  const objectUrl = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = objectUrl;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(objectUrl), 1500);
}

export function formatDateTime(isoString) {
  if (!isoString) return { date: '—', time: '—', full: '—' };
  const hasZone = /[zZ]|[+-]\d{2}:\d{2}$/.test(isoString);
  const parsed = new Date(hasZone ? isoString : `${isoString}Z`);
  if (Number.isNaN(parsed.getTime())) return { date: isoString, time: '', full: isoString };
  return {
    date: parsed.toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: '2-digit' }),
    time: parsed.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
    full: parsed.toLocaleString(undefined, {
      year: 'numeric',
      month: 'short',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
    }),
  };
}

export default api;
