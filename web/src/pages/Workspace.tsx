import { useEffect, useState } from "react";
import { api, fmt, runJob, type Experiment, type JobSummary } from "../api";
import { useApp } from "../App";
import { ErrorBox, JobProgress } from "../components/common";

export default function Workspace() {
  const { models, refresh, navigate, setModel } = useApp();
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [job, setJob] = useState<JobSummary | null>(null);
  const [error, setError] = useState<unknown>(null);

  const loadExperiments = () =>
    api.get<{ experiments: Experiment[] }>("/experiments").then((r) => setExperiments(r.experiments)).catch(setError);

  useEffect(() => {
    loadExperiments();
  }, []);

  const load = async (id: string) => {
    setError(null);
    try {
      const j = await api.post<JobSummary>("/models/load", { model: id });
      setJob(j);
      const done = await runJob(j.id, setJob);
      if (done.status === "completed") setModel(id);
      refresh();
    } catch (e) {
      setError(e);
    }
  };

  return (
    <>
      <h1>Workspace</h1>
      <p className="lede">
        Load an allowlisted model, then inspect predictions in the Token lens or run an activation-patching
        sweep in the Intervention lab. Attention is a descriptive signal; patching measures the effect of one
        specific intervention under the selected setup, not a universal causal explanation.
      </p>
      <ErrorBox error={error} />
      <JobProgress job={job} onCancel={() => job && api.post(`/jobs/${job.id}/cancel`)} />

      <h2>Models</h2>
      <div className="panel">
        <table>
          <thead>
            <tr>
              <th>model</th>
              <th>status</th>
              <th>revision</th>
              <th className="num">layers</th>
              <th className="num">est. RAM</th>
              <th>license</th>
              <th>weights hash</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.id}>
                <td>
                  <div>{m.id}</div>
                  <div className="muted" style={{ fontSize: 12 }}>{m.repository}</div>
                </td>
                <td><span className={`badge ${m.status}`}>{m.status}</span></td>
                <td className="mono" title={m.revision}>{m.revision.slice(0, 10)}</td>
                <td className="num">{m.n_layers}</td>
                <td className="num">{m.estimated_ram_mb} MB</td>
                <td>{m.license}</td>
                <td className="mono muted" title={m.model_hash ?? ""}>
                  {m.model_hash ? m.model_hash.slice(0, 12) : "not loaded yet"}
                </td>
                <td>
                  {m.loaded ? (
                    <span className="good">loaded</span>
                  ) : (
                    <button onClick={() => load(m.id)} disabled={job?.status === "running"}>Load</button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h2>Recent experiments</h2>
      <div className="panel">
        {experiments.length === 0 ? (
          <p className="muted">No experiments yet. Start one in the Intervention lab.</p>
        ) : (
          <table>
            <thead>
              <tr>
                <th>name</th>
                <th>kind</th>
                <th>model</th>
                <th>status</th>
                <th className="num">baseline metric</th>
                <th>updated</th>
              </tr>
            </thead>
            <tbody>
              {experiments.map((e) => (
                <tr key={e.id} className="clickable" tabIndex={0}
                  onClick={() => navigate(e.kind === "circuit" ? "circuits" : "lab", { experiment: e.id })}
                  onKeyDown={(ev) => ev.key === "Enter" && navigate(e.kind === "circuit" ? "circuits" : "lab", { experiment: e.id })}>
                  <td>{e.pinned ? "📌 " : ""}{e.name}</td>
                  <td>{e.kind}</td>
                  <td>{e.model}</td>
                  <td><span className={`badge ${e.status}`}>{e.status}</span></td>
                  <td className="num">{fmt(e.latest_baseline)}</td>
                  <td className="muted">{new Date(e.updated_at * 1000).toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        <div className="row" style={{ marginTop: 10 }}>
          <button onClick={() => navigate("lab")}>New patching experiment</button>
          <button className="secondary" onClick={loadExperiments}>Refresh</button>
        </div>
      </div>
    </>
  );
}
