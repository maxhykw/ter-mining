import type {
  GenerateRequest,
  GenerateResponse,
  JobStatusResponse,
  JobSummary,
} from '../types/api';

const BASE = '/api';

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  if (!res.ok) {
    const detail = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(detail?.detail ?? `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

// ── Health ───────────────────────────────────────────────────────────────────

export async function checkHealth(): Promise<{ status: string }> {
  return request('/health');
}

// ── Generation ───────────────────────────────────────────────────────────────

export async function submitGenerate(body: GenerateRequest): Promise<GenerateResponse> {
  return request('/generate', {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

export async function getExampleConfigs(): Promise<Record<string, unknown>> {
  return request('/configs/examples');
}

// ── Jobs ─────────────────────────────────────────────────────────────────────

export async function listJobs(): Promise<JobSummary[]> {
  return request('/jobs');
}

export async function getJobStatus(jobId: string): Promise<JobStatusResponse> {
  return request(`/jobs/${jobId}`);
}

/**
 * Open an SSE stream for a job.  The returned EventSource emits log lines as
 * plain-text `data` events.  The stream closes when the backend sends
 * `[STATUS:done]` or `[STATUS:error]`.
 */
export function openJobStream(jobId: string): EventSource {
  return new EventSource(`${BASE}/jobs/${jobId}/stream`);
}

// ── File downloads ────────────────────────────────────────────────────────────

export function downloadUrl(jobId: string, fileKey: string): string {
  return `${BASE}/download/${jobId}/${fileKey}`;
}

// ── OFAT experiment results ───────────────────────────────────────────────────

export interface OFATDimension {
  mode: string;
  dimension: string;
}

/** Row shape for pre-computed global results (run_ofat.py with mock) */
export interface OFATGlobalRow {
  dimension: string;
  value: number | string;
  algorithm: string;
  support_threshold: number;
  avg_runtime_ms: number;
  std_runtime_ms: number;
  avg_num_patterns: number;
  std_num_patterns: number;
  avg_recall: number;
  std_recall: number;
  num_runs: number;
}

/** Row shape for per-job real SPMF results */
export interface OFATJobRow {
  dimension: string;
  value: number | string;
  algorithm: string;
  support_threshold: number;
  runtime_ms: number | null;
  num_patterns: number | null;
  recall: number | null;
  // True when the HUIM streaming parser hit its line cap (combinatorial
  // explosion); num_patterns then under-reports the true count.
  capped?: boolean;
  error?: string | null;
}

export interface OFATJobResult {
  job_id: string;
  mode: string;
  status: string;
  dimensions: Record<string, OFATJobRow[]>;
}

export interface OFATStatus {
  job_id: string;
  status: 'idle' | 'running' | 'done' | 'error';
  progress: number;
  error: string | null;
}

// Global (pre-computed) endpoints
export async function listOFATDimensions(): Promise<OFATDimension[]> {
  const res = await request<{ dimensions: OFATDimension[] }>('/ofat/global/dimensions');
  return res.dimensions;
}

export async function getOFATGlobalResults(mode: string, dimension: string): Promise<OFATGlobalRow[]> {
  return request<OFATGlobalRow[]>(`/ofat/global/${mode}/${dimension}`);
}

// Per-job (real SPMF) endpoints
export async function runOFATForJob(jobId: string): Promise<{ job_id: string; status: string }> {
  return request(`/ofat/run/${jobId}`, { method: 'POST' });
}

export async function getOFATStatus(jobId: string): Promise<OFATStatus> {
  return request<OFATStatus>(`/ofat/status/${jobId}`);
}

export async function getOFATJobResults(jobId: string): Promise<OFATJobResult> {
  return request<OFATJobResult>(`/ofat/results/${jobId}`);
}
