import { useEffect, useState } from "react";
import { api, fmt, type Experiment } from "../api";
import { useApp } from "../App";
import { ErrorBox } from "../components/common";

interface CompareResult {
  status: "reproduced" | "not_reproduced" | "different_setup";
  tolerance: { atol: number; rtol: number };
  a: { run_id: string; name: string };
  b: { run_id: string; name: string };
  baseline_metric: { a: number | null; b: number | null; delta: number | null };
  config_diff: Record<string, { a: unknown; b: unknown }>;
  provenance_diff: Record<string, { a: unknown; b: unknown }>;
  environment_diff: Record<string, { a: unknown; b: unknown }>;
  arrays: Record<string, { status: string; max_abs_diff?: number; n_different?: number }>;
  note: string;
}

function DiffTable({ title, diff }: { title: string; diff: Record<string, { a: unknown; b: unknown }> }) {
  const keys = Object.keys(diff);
  return (
    <>
      <h3>{title}</h3>
      {keys.length === 0 ? (
        <p className="good" style={{ margin: 0 }}>identical</p>
      ) : (
        <table>
          <thead><tr><th>field</th><th>A</th><th>B</th></tr></thead>
          <tbody>
            {keys.map((k) => (
              <tr key={k}>
                <td>{k}</td>
                <td className="mono">{JSON.stringify(diff[k].a)}</td>
                <td className="mono">{JSON.stringify(diff[k].b)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </>
  );
}

export default function Compare() {
  const { params } = useApp();
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [a, setA] = useState(params.get("a") ?? "");
  const [b, setB] = useState(params.get("b") ?? "");
  const [res, setRes] = useState<CompareResult | null>(null);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    api.get<{ experiments: Experiment[] }>("/experiments").then((r) => setExperiments(r.experiments)).catch(setError);
  }, []);

  const withRuns = experiments.filter((e) => e.latest_run_id);
  const pinned = withRuns.filter((e) => e.pinned);
  const ordered = [...pinned, ...withRuns.filter((e) => !e.pinned)];

  const compare = async () => {
    setError(null);
    try {
      setRes(await api.get<CompareResult>(`/compare?a=${a}&b=${b}`));
    } catch (e) {
      setError(e);
    }
  };

  const picker = (value: string, onChange: (v: string) => void, label: string) => (
    <label style={{ minWidth: 320 }}>
      {label}
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="">— choose a run —</option>
        {ordered.map((e) => (
          <option key={e.latest_run_id!} value={e.latest_run_id!}>
            {e.pinned ? "📌 " : ""}{e.name} · {e.kind} · {e.latest_run_id}
          </option>
        ))}
      </select>
    </label>
  );

  return (
    <>
      <h1>Compare</h1>
      <p className="lede">
        Compare two runs: configuration, model/tokenizer provenance, environment and every stored array.
        Identical setups whose arrays agree within tolerance are marked reproduced.
      </p>
      <div className="panel row">
        {picker(a, setA, "Run A")}
        {picker(b, setB, "Run B")}
        <button onClick={compare} disabled={!a || !b}>Compare</button>
      </div>
      <ErrorBox error={error} />

      {res && (
        <div className="panel" style={{ marginTop: 14 }}>
          <div className="row" style={{ alignItems: "center", gap: 20 }}>
            <span className={`badge ${res.status}`} style={{ fontSize: 13 }}>{res.status.replace("_", " ")}</span>
            <span className="mono muted">atol {res.tolerance.atol} · rtol {res.tolerance.rtol}</span>
          </div>
          <h3>Baseline metric</h3>
          <div className="mono">A {fmt(res.baseline_metric.a)} · B {fmt(res.baseline_metric.b)} · B−A {fmt(res.baseline_metric.delta, 6)}</div>
          <DiffTable title="Configuration differences" diff={res.config_diff} />
          <DiffTable title="Provenance differences" diff={res.provenance_diff} />
          <DiffTable title="Environment differences" diff={res.environment_diff} />
          <h3>Arrays</h3>
          <table>
            <thead><tr><th>array</th><th>status</th><th className="num">max |A−B|</th></tr></thead>
            <tbody>
              {Object.entries(res.arrays).map(([name, v]) => (
                <tr key={name}>
                  <td className="mono">{name}</td>
                  <td><span className={`badge ${v.status}`}>{v.status}</span></td>
                  <td className="num">
                    {v.max_abs_diff !== undefined ? v.max_abs_diff.toExponential(2) : v.n_different !== undefined ? `${v.n_different} differ` : "n/a"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted" style={{ fontSize: 12 }}>{res.note}</p>
        </div>
      )}
    </>
  );
}
