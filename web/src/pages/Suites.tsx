import { useEffect, useRef, useState } from "react";
import { api, fmt } from "../api";
import { useApp } from "../App";
import { ErrorBox } from "../components/common";

interface Stats { n: number; mean: number; median: number; min: number; max: number; p10: number; p90: number }

interface SuiteCase {
  idx: number;
  name: string;
  experiment_id: string | null;
  run_id: string | null;
  status: "pending" | "running" | "ok" | "error" | "cancelled";
  error: { code: string; message: string } | null;
  baseline: number | null;
  source: number | null;
  delta_max: number | null;
  seconds: number | null;
  check_result: "pass" | "fail" | null;
}

interface Suite {
  id: string;
  name: string;
  status: "running" | "completed" | "cancelled" | "failed";
  error: { code: string; message: string } | null;
  created_at: number;
  finished_at: number | null;
  definition: { name: string; description?: string; defaults?: Record<string, unknown>; cases: unknown[] };
  cases: SuiteCase[];
  aggregate: {
    n_cases: number; n_ok: number; n_errors: number; n_cancelled: number; n_pending: number;
    n_checks_passed: number; n_checks_failed: number;
    clean_minus_corrupt_gap: Stats | null; baseline_metric: Stats | null; delta_max: Stats | null; seconds: Stats | null;
  };
}

interface SuiteListItem {
  id: string; name: string; status: Suite["status"]; created_at: number;
  n_cases: number; n_ok: number; n_errors: number; n_checks_failed: number;
}

interface Example { file: string; name: string; description: string; n_cases: number; definition: unknown }

const gap = (c: SuiteCase) => (c.source != null && c.baseline != null ? c.source - c.baseline : null);
const CASE_BADGE: Record<SuiteCase["status"], string> = {
  pending: "queued", running: "running", ok: "completed", error: "failed", cancelled: "cancelled",
};

/** One dot per completed case on a shared axis of clean − corrupted metric gap. */
function GapStrip({ cases, onOpen }: { cases: SuiteCase[]; onOpen: (c: SuiteCase) => void }) {
  const pts = cases.filter((c) => gap(c) != null);
  const [hover, setHover] = useState<SuiteCase | null>(null);
  if (!pts.length) return <p className="muted">No completed cases with a clean/corrupted pair yet.</p>;
  const vals = pts.map((c) => gap(c)!);
  const lo = Math.min(0, ...vals);
  const hi = Math.max(0, ...vals);
  const pad = (hi - lo || 1) * 0.06;
  const [a, b] = [lo - pad, hi + pad];
  const W = 720, H = 120, L = 16, R = 16, Y = 54;
  const x = (v: number) => L + ((v - a) / (b - a)) * (W - L - R);
  const step = niceStep((b - a) / 6);
  const ticks: number[] = [];
  for (let t = Math.ceil(a / step) * step; t <= b + 1e-9; t += step) ticks.push(Number(t.toFixed(10)));
  // Jitter vertically by rank so coincident cases stay visible and hoverable.
  const sorted = [...pts].sort((p, q) => gap(p)! - gap(q)!);
  const yOf = new Map<number, number>();
  sorted.forEach((c, i) => {
    const near = sorted.slice(0, i).filter((d) => Math.abs(x(gap(d)!) - x(gap(c)!)) < 10).length;
    yOf.set(c.idx, Y + ((near % 5) - 2) * 9);
  });
  return (
    <div style={{ position: "relative" }}>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ maxWidth: W, display: "block" }} role="img"
        aria-label={`Clean minus corrupted metric gap for ${pts.length} cases, from ${fmt(Math.min(...vals))} to ${fmt(Math.max(...vals))}`}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={18} y2={H - 26} className="strip-grid" />
            <text x={x(t)} y={H - 10} textAnchor="middle" className="strip-tick">{fmt(t, 2)}</text>
          </g>
        ))}
        <line x1={x(0)} x2={x(0)} y1={12} y2={H - 26} className="strip-zero" />
        <text x={x(0) + 4} y={14} className="strip-tick">0 = no gap</text>
        {sorted.map((c) => (
          <circle key={c.idx} cx={x(gap(c)!)} cy={yOf.get(c.idx)} r={hover?.idx === c.idx ? 6 : 4.5}
            className={`strip-dot${c.check_result === "fail" ? " fail" : ""}`} tabIndex={0} role="button"
            aria-label={`${c.name}: gap ${fmt(gap(c))}${c.check_result ? `, check ${c.check_result}` : ""}. Open run.`}
            onMouseEnter={() => setHover(c)} onMouseLeave={() => setHover(null)}
            onFocus={() => setHover(c)} onBlur={() => setHover(null)}
            onClick={() => onOpen(c)} onKeyDown={(e) => e.key === "Enter" && onOpen(c)} />
        ))}
        {/* larger invisible hit targets */}
        {sorted.map((c) => (
          <circle key={`hit${c.idx}`} cx={x(gap(c)!)} cy={yOf.get(c.idx)} r={9} fill="transparent"
            onMouseEnter={() => setHover(c)} onMouseLeave={() => setHover(null)} onClick={() => onOpen(c)}
            style={{ cursor: "pointer" }} aria-hidden />
        ))}
      </svg>
      {hover && (
        <div className="tooltip" style={{
          left: `${(x(gap(hover)!) / W) * 100}%`, top: 0,
          // Keep the tooltip inside the panel at either end of the axis.
          transform: `translate(${x(gap(hover)!) / W > 0.7 ? "-100%" : x(gap(hover)!) / W < 0.3 ? "0" : "-50%"}, -100%)`,
        }}>
          <div>{hover.name}</div>
          <div className="mono">gap {fmt(gap(hover))} · clean {fmt(hover.source)} · corrupted {fmt(hover.baseline)}</div>
          {hover.check_result && <div>check: {hover.check_result === "pass" ? "✓ pass" : "✕ fail"}</div>}
        </div>
      )}
    </div>
  );
}

function niceStep(raw: number): number {
  const p = 10 ** Math.floor(Math.log10(raw || 1));
  const m = raw / p;
  return (m < 1.5 ? 1 : m < 3 ? 2 : m < 7 ? 5 : 10) * p;
}

function Tile({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="tile">
      <div className="muted" style={{ fontSize: 12 }}>{label}</div>
      <div className="mono tile-value">{value}</div>
      {sub && <div className="muted mono" style={{ fontSize: 11 }}>{sub}</div>}
    </div>
  );
}

export default function Suites() {
  const { params, navigate } = useApp();
  const [examples, setExamples] = useState<Example[]>([]);
  const [text, setText] = useState("");
  const [list, setList] = useState<SuiteListItem[]>([]);
  const [suite, setSuite] = useState<Suite | null>(null);
  const [error, setError] = useState<unknown>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const sid = params.get("suite");

  const refreshList = () => api.get<{ suites: SuiteListItem[] }>("/suites").then((r) => setList(r.suites)).catch(setError);

  useEffect(() => {
    api.get<{ examples: Example[] }>("/suites/examples").then((r) => {
      setExamples(r.examples);
      const first = r.examples.find((e) => e.file === "fixture_sanity.json") ?? r.examples[0];
      if (first) setText((t) => t || JSON.stringify(first.definition, null, 2));
    }).catch(setError);
    refreshList();
  }, []);

  useEffect(() => {
    if (!sid) {
      setSuite(null);
      return;
    }
    let stop = false;
    let timer: number | undefined;
    const tick = async () => {
      try {
        const s = await api.get<Suite>(`/suites/${sid}`);
        if (stop) return;
        setSuite(s);
        if (s.status === "running") timer = window.setTimeout(tick, 700);
        else refreshList();
      } catch (e) {
        if (!stop) setError(e);
      }
    };
    tick();
    return () => {
      stop = true;
      window.clearTimeout(timer);
    };
  }, [sid]);

  const start = async () => {
    setError(null);
    let def: unknown;
    try {
      def = JSON.parse(text);
    } catch (e) {
      setError(new Error(`Suite JSON does not parse: ${(e as Error).message}`));
      return;
    }
    try {
      const s = await api.post<Suite>("/suites", def);
      refreshList();
      navigate("suites", { suite: s.id });
    } catch (e) {
      setError(e);
    }
  };

  const loadFile = async (f: File | undefined) => {
    if (!f) return;
    setText(await f.text());
  };

  const openCase = (c: SuiteCase) => {
    if (!c.experiment_id) return;
    const kind = (suite?.definition.defaults?.kind as string | undefined) ?? "patching";
    navigate(kind === "circuit" ? "circuits" : "lab", { experiment: c.experiment_id });
  };

  const agg = suite?.aggregate;
  const g = agg?.clean_minus_corrupt_gap;
  const done = agg ? agg.n_cases - agg.n_pending : 0;

  return (
    <>
      <h1>Prompt suites</h1>
      <p className="lede">
        Run the same experiment over a curated list of prompt pairs. Every case is an ordinary experiment
        with its own run, provenance and export; the suite links them and shows how the metric is distributed
        across cases. Checks are sanity checks on these prompts, not evidence about mechanisms.
      </p>

      <div className="grid2">
        <div className="panel stack">
          <h3 style={{ margin: 0 }}>New suite</h3>
          <div className="row">
            <label style={{ flex: 1 }}>
              Example
              <select value="" onChange={(e) => {
                const ex = examples.find((x) => x.file === e.target.value);
                if (ex) setText(JSON.stringify(ex.definition, null, 2));
              }}>
                <option value="">Load an example…</option>
                {examples.map((e) => (
                  <option key={e.file} value={e.file}>{e.name} ({e.n_cases} cases)</option>
                ))}
              </select>
            </label>
            <button className="secondary" onClick={() => fileRef.current?.click()}>Open JSON file…</button>
            <input ref={fileRef} type="file" accept=".json,application/json" hidden aria-label="Suite JSON file"
              onChange={(e) => loadFile(e.target.files?.[0])} />
          </div>
          <label>
            Suite definition (JSON: name, description, defaults, cases)
            <textarea className="mono" value={text} onChange={(e) => setText(e.target.value)} rows={12} spellCheck={false}
              style={{ fontSize: 12 }} />
          </label>
          <div className="row">
            <button onClick={start} disabled={!text.trim() || suite?.status === "running"}>Run suite</button>
            <span className="muted" style={{ fontSize: 12 }}>
              All cases are validated before the first one runs. One suite runs at a time.
            </span>
          </div>
          <ErrorBox error={error} />
        </div>

        <div className="panel">
          <h3 style={{ marginTop: 0 }}>Saved suites</h3>
          {list.length === 0 ? <p className="muted">None yet.</p> : (
            <table>
              <thead><tr><th>name</th><th>status</th><th className="num">ok</th><th className="num">checks failed</th><th>started</th></tr></thead>
              <tbody>
                {list.map((s) => (
                  <tr key={s.id} className={`clickable${s.id === sid ? " selected" : ""}`} tabIndex={0}
                    onClick={() => navigate("suites", { suite: s.id })}
                    onKeyDown={(e) => e.key === "Enter" && navigate("suites", { suite: s.id })}>
                    <td>{s.name}</td>
                    <td><span className={`badge ${s.status}`}>{s.status}</span></td>
                    <td className="num">{s.n_ok}/{s.n_cases}</td>
                    <td className="num">{s.n_checks_failed}</td>
                    <td className="muted mono">{new Date(s.created_at * 1000).toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>

      {suite && agg && (
        <>
          <h2>
            {suite.name} <span className={`badge ${suite.status}`}>{suite.status}</span>
          </h2>
          {suite.definition.description && <p className="muted" style={{ marginTop: 0 }}>{suite.definition.description}</p>}
          {suite.status === "running" && (
            <div className="panel row" style={{ alignItems: "center" }}>
              <span className="mono">{done}/{agg.n_cases} cases</span>
              <progress value={done} max={agg.n_cases} style={{ flex: 1 }} aria-label="Suite progress" />
              <button className="secondary" onClick={() => api.post(`/suites/${suite.id}/cancel`).catch(setError)}>Cancel suite</button>
            </div>
          )}
          {suite.error && <ErrorBox error={suite.error} />}

          <div className="tiles">
            <Tile label="cases completed" value={`${agg.n_ok} / ${agg.n_cases}`}
              sub={[agg.n_errors && `${agg.n_errors} error`, agg.n_cancelled && `${agg.n_cancelled} cancelled`].filter(Boolean).join(" · ") || undefined} />
            <Tile label="sanity checks" value={agg.n_checks_passed + agg.n_checks_failed ? `${agg.n_checks_passed} ✓ · ${agg.n_checks_failed} ✕` : "none defined"} />
            <Tile label="median clean − corrupted gap" value={g ? fmt(g.median) : "—"} sub={g ? `range ${fmt(g.min, 2)} … ${fmt(g.max, 2)}` : undefined} />
            <Tile label="median max patch Δ" value={agg.delta_max ? fmt(agg.delta_max.median) : "—"} />
            <Tile label="median seconds per case" value={agg.seconds ? agg.seconds.median.toFixed(2) : "—"}
              sub={agg.seconds ? `first case includes model load` : undefined} />
          </div>

          <div className="panel" style={{ marginTop: 14 }}>
            <h3 style={{ marginTop: 0 }}>Clean − corrupted metric gap per case</h3>
            <p className="muted" style={{ fontSize: 12, marginTop: 0 }}>
              metric = logit(target) − logit(alternative) at the final position. Each dot is one case; hollow
              red dots failed their check. Click a dot or a row to open that run.
            </p>
            <GapStrip cases={suite.cases} onOpen={openCase} />
          </div>

          <div className="panel" style={{ marginTop: 14 }}>
            <table aria-label="Suite cases">
              <thead>
                <tr>
                  <th>#</th><th>case</th><th>status</th>
                  <th className="num">corrupted</th><th className="num">clean</th><th className="num">gap</th>
                  <th className="num">max patch Δ</th><th>check</th><th className="num">s</th><th>run</th>
                </tr>
              </thead>
              <tbody>
                {suite.cases.map((c) => (
                  <tr key={c.idx}>
                    <td className="muted">{c.idx + 1}</td>
                    <td>{c.name}</td>
                    <td><span className={`badge ${CASE_BADGE[c.status]}`}>{c.status}</span></td>
                    {c.status === "error" ? (
                      <td colSpan={6} className="err" style={{ fontSize: 12 }}>{c.error?.code}: {c.error?.message}</td>
                    ) : (
                      <>
                        <td className="num">{fmt(c.baseline)}</td>
                        <td className="num">{fmt(c.source)}</td>
                        <td className="num">{fmt(gap(c))}</td>
                        <td className="num">{fmt(c.delta_max)}</td>
                        <td style={{ whiteSpace: "nowrap" }}>{c.check_result === "pass" ? <span className="ok">✓ pass</span> : c.check_result === "fail" ? <span className="err">✕ fail</span> : <span className="muted">—</span>}</td>
                        <td className="num">{c.seconds != null ? c.seconds.toFixed(2) : ""}</td>
                      </>
                    )}
                    <td>
                      {c.run_id ? (
                        <button className="secondary" onClick={() => openCase(c)} aria-label={`Open run for ${c.name}`}>Open</button>
                      ) : null}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </>
  );
}
