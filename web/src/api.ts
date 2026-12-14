// Thin typed client for the local Anatomica API.

export const API_BASE = import.meta.env.DEV ? "/api" : "";

export interface ApiErrorBody {
  code: string;
  message: string;
  details?: Record<string, unknown>;
}

export class ApiError extends Error {
  constructor(public status: number, public body: ApiErrorBody) {
    super(body.message);
  }
}

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const res = await fetch(API_BASE + path, {
    method,
    headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    let err: ApiErrorBody = { code: "http_" + res.status, message: res.statusText };
    try {
      const j = await res.json();
      if (j.error) err = j.error;
      else if (j.detail) err = { code: "validation", message: formatDetail(j.detail) };
    } catch {
      /* non-JSON error */
    }
    throw new ApiError(res.status, err);
  }
  return res.json() as Promise<T>;
}

function formatDetail(detail: unknown): string {
  if (Array.isArray(detail)) {
    return detail
      .map((d: { loc?: unknown[]; msg?: string }) => `${(d.loc ?? []).slice(1).join(".")}: ${d.msg}`)
      .join("; ");
  }
  return String(detail);
}

export const api = {
  get: <T>(p: string) => request<T>("GET", p),
  post: <T>(p: string, b?: unknown) => request<T>("POST", p, b ?? {}),
  put: <T>(p: string, b: unknown) => request<T>("PUT", p, b),
  del: <T>(p: string) => request<T>("DELETE", p),
};

// ---------------------------------------------------------------- types
export interface TokenInfo {
  position: number;
  id: number;
  text: string;
}

export interface TopK {
  rank: number;
  id: number;
  text: string;
  logit: number;
  prob: number;
}

export interface ModelEntry {
  id: string;
  family: string;
  repository: string;
  revision: string;
  license: string;
  n_layers: number;
  n_heads: number;
  d_model: number;
  status: string;
  notes: string;
  estimated_ram_mb: number;
  capabilities: string[];
  model_hash: string | null;
  loaded: boolean;
  last_loaded: Record<string, unknown> | null;
}

export interface JobSummary {
  id: string;
  kind: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  progress: { done: number; total: number; message: string } | null;
  error: ApiErrorBody | null;
  meta: Record<string, unknown>;
  result?: unknown;
}

export interface ExperimentConfig {
  name: string;
  kind: "inspect" | "patching" | "ablation";
  model: string;
  device?: string;
  dtype?: string;
  seed: number;
  prepend_bos: boolean;
  top_k: number;
  prompt?: string | null;
  clean_prompt?: string | null;
  corrupt_prompt?: string | null;
  target?: string | null;
  alternative?: string | null;
  hook: "resid_pre" | "attn_out" | "mlp_out" | "z";
  layers?: number[] | null;
  columns?: number[] | null;
  head_positions?: number[] | null;
}

export interface Experiment {
  id: string;
  name: string;
  kind: string;
  model: string;
  status: string;
  configuration: ExperimentConfig;
  pinned: boolean;
  error: ApiErrorBody | null;
  created_at: number;
  updated_at: number;
  latest_run_id?: string | null;
  latest_baseline?: number | null;
  runs?: { id: string; baseline_metric: number | null; created_at: number }[];
}

export interface SweepSummary {
  tokens: TokenInfo[];
  source_tokens: TokenInfo[] | null;
  alignment: { position: number; clean: string; corrupt: string; differs: boolean }[] | null;
  layers: number[];
  columns: number[];
  column_kind: "position" | "head";
  target: { text: string; id: number };
  alternative: { text: string; id: number };
  base_metric: number;
  source_metric: number | null;
  base_top_k: TopK[];
  source_top_k: TopK[] | null;
  base_target_logit: number;
  base_alternative_logit: number;
  delta_min: number;
  delta_max: number;
}

export interface Run {
  id: string;
  experiment_id: string;
  input_ids: number[];
  baseline_metric: number | null;
  summary: SweepSummary & Record<string, unknown>;
  provenance: Record<string, unknown> & { environment: Record<string, unknown> };
  artifact_refs: Record<string, string>;
  timing: { seconds: number; worker_rss_mb: number | null } | null;
  created_at: number;
}

export interface Tensor {
  name: string;
  shape: number[];
  dtype: string;
  data: unknown;
}

// ------------------------------------------------------------- job events
export function watchJob(
  jobId: string,
  onUpdate: (job: JobSummary) => void,
): () => void {
  const es = new EventSource(`${API_BASE}/jobs/${jobId}/events`);
  const state: JobSummary = {
    id: jobId,
    kind: "",
    status: "queued",
    progress: null,
    error: null,
    meta: {},
  };
  es.addEventListener("started", () => onUpdate({ ...state, status: "running" }));
  es.addEventListener("progress", (e) => {
    const d = JSON.parse((e as MessageEvent).data);
    state.status = "running";
    state.progress = { done: d.done, total: d.total, message: d.message };
    onUpdate({ ...state });
  });
  es.addEventListener("end", (e) => {
    onUpdate(JSON.parse((e as MessageEvent).data));
    es.close();
  });
  es.onerror = () => {
    // The stream closes after "end"; on a real failure poll the job once.
    es.close();
    api.get<JobSummary>(`/jobs/${jobId}`).then(onUpdate).catch(() => undefined);
  };
  return () => es.close();
}

export function runJob(jobId: string, onProgress?: (j: JobSummary) => void): Promise<JobSummary> {
  return new Promise((resolve) => {
    watchJob(jobId, (j) => {
      onProgress?.(j);
      if (j.status === "completed" || j.status === "failed" || j.status === "cancelled") resolve(j);
    });
  });
}

export function showToken(text: string): string {
  return text.replace(/ /g, "␣").replace(/\n/g, "⏎").replace(/\t/g, "⇥");
}

export function fmt(x: number | null | undefined, digits = 4): string {
  if (x === null || x === undefined || Number.isNaN(x)) return "n/a";
  return (x >= 0 ? "+" : "") + x.toFixed(digits);
}
