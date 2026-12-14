import { useEffect, useState } from "react";
import { api } from "../api";
import { useApp } from "../App";
import { ErrorBox } from "../components/common";

interface SettingsData {
  home: string;
  device: string;
  dtype: string;
  max_seq_len: number;
  max_cache_mb: number;
  max_queued_jobs: number;
  max_sweep_cells: number;
  patch_batch_size: number;
  memory_budget_mb: number;
  host: string;
  port: number;
}

interface SystemData {
  devices: string[];
  artifact_bytes: number;
  worker: { worker_rss_mb: number | null; cache_bytes: number; cache_budget_bytes: number; pid: number };
}

const NUMERIC: { key: keyof SettingsData; label: string; help: string }[] = [
  { key: "max_seq_len", label: "Max sequence length (tokens)", help: "Longer prompts are rejected before running." },
  { key: "max_cache_mb", label: "Tensor cache budget (MB)", help: "LRU cache of attention patterns inside the worker." },
  { key: "max_queued_jobs", label: "Max queued jobs", help: "Further submissions get a queue-full error." },
  { key: "max_sweep_cells", label: "Max sweep cells", help: "Layers × positions (or heads) per patching run." },
  { key: "patch_batch_size", label: "Patch batch size", help: "Cells evaluated per forward pass; lower uses less memory." },
  { key: "memory_budget_mb", label: "Memory budget (MB)", help: "Models whose estimate exceeds this are refused." },
];

export default function SettingsPage() {
  const { refresh } = useApp();
  const [s, setS] = useState<SettingsData | null>(null);
  const [sys, setSys] = useState<SystemData | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);

  const load = () => {
    api.get<SettingsData>("/settings").then(setS).catch(setError);
    api.get<SystemData>("/system").then(setSys).catch(setError);
  };
  useEffect(load, []);

  const save = async () => {
    if (!s) return;
    setError(null);
    try {
      const { home: _home, host: _host, port: _port, ...rest } = s;
      setS(await api.put<SettingsData>("/settings", rest));
      setMsg("Saved.");
      refresh();
    } catch (e) {
      setError(e);
    }
  };

  const act = async (path: string, label: string) => {
    setError(null);
    try {
      const r = await api.post<Record<string, unknown>>(path);
      setMsg(`${label}: ${JSON.stringify(r)}`);
      load();
      refresh();
    } catch (e) {
      setError(e);
    }
  };

  if (!s) return <ErrorBox error={error} />;
  return (
    <>
      <h1>Settings</h1>
      <p className="lede">
        Everything runs locally on {s.host}:{s.port}. Data lives in <span className="mono">{s.home}</span>.
        No telemetry; prompts never leave this machine. Model weights download only from allowlisted
        repositories at pinned revisions, safetensors only, without remote code.
      </p>
      <div className="grid2">
        <div className="panel stack">
          <h3>Compute</h3>
          <div className="row">
            <label>
              Device
              <select value={s.device} onChange={(e) => setS({ ...s, device: e.target.value })}>
                {(sys?.devices ?? ["cpu"]).map((d) => <option key={d}>{d}</option>)}
              </select>
            </label>
            <label>
              dtype
              <select value={s.dtype} onChange={(e) => setS({ ...s, dtype: e.target.value })}>
                <option>float32</option>
                <option>bfloat16</option>
                <option>float16</option>
              </select>
            </label>
          </div>
          <p className="muted" style={{ fontSize: 12, margin: 0 }}>
            CPU float32 is the verified configuration. GPU and reduced precision differ numerically; compare
            runs with tolerances.
          </p>
          <h3>Resource budgets</h3>
          {NUMERIC.map((f) => (
            <label key={f.key}>
              {f.label}
              <input type="number" className="mono" value={s[f.key] as number}
                onChange={(e) => setS({ ...s, [f.key]: Number(e.target.value) })} />
              <span style={{ fontSize: 11 }}>{f.help}</span>
            </label>
          ))}
          <div className="row">
            <button onClick={save}>Save settings</button>
          </div>
        </div>
        <div className="panel stack">
          <h3>Worker &amp; storage</h3>
          <dl className="kv">
            <dt>worker pid</dt><dd>{sys?.worker.pid ?? "n/a"}</dd>
            <dt>worker RSS</dt><dd>{sys?.worker.worker_rss_mb != null ? `${Math.round(sys.worker.worker_rss_mb)} MB` : "n/a"}</dd>
            <dt>tensor cache</dt><dd>{sys ? `${(sys.worker.cache_bytes / 2 ** 20).toFixed(1)} / ${(sys.worker.cache_budget_bytes / 2 ** 20).toFixed(0)} MB` : "n/a"}</dd>
            <dt>artifacts on disk</dt><dd>{sys ? `${(sys.artifact_bytes / 2 ** 20).toFixed(2)} MB` : "n/a"}</dd>
          </dl>
          <div className="row">
            <button className="secondary" onClick={() => act("/cleanup", "Cleanup")}>Clear cache &amp; orphaned artifacts</button>
            <button className="danger" onClick={() => act("/models/unload", "Unload")}>Unload model</button>
          </div>
        </div>
      </div>
      {msg && <div className="notice mono">{msg}</div>}
      <ErrorBox error={error} />
    </>
  );
}
