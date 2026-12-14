import { useEffect, useState } from "react";
import { api, fmt, runJob, showToken, type Experiment, type JobSummary, type Run, type TokenInfo } from "../api";
import { useApp } from "../App";
import { Annotations, type AnnotationTarget } from "../components/Annotations";
import { Heatmap } from "../components/Heatmap";
import { PathGraph, type Edge } from "../components/PathGraph";
import { ErrorBox, JobProgress, Metric, TokenStrip } from "../components/common";

interface CircuitSummary {
  tokens: TokenInfo[];
  source_tokens: TokenInfo[];
  alignment: { position: number; differs: boolean }[];
  target: { text: string };
  alternative: { text: string };
  n_layers: number;
  n_heads: number;
  base_metric: number;
  source_metric: number;
  head_delta: number[][];
  dla_clean: number[][];
  dla_corrupt: number[][];
  selection: string;
  heads: number[][];
  joint: {
    mode: "patch" | "zero";
    base_metric: number;
    joint_metric: number;
    joint_delta: number;
    leave_one_out: { head: number[]; metric: number; contribution_within_set: number }[];
  };
  edges: (Edge & { path_metric: number; path_delta: number })[];
  caveat: string;
}

const MAPS = {
  head_delta: "Head patching Δ (clean → corrupted, all positions)",
  dla_clean: "Direct logit attribution, clean run (descriptive)",
  dla_corrupt: "Direct logit attribution, corrupted run (descriptive)",
} as const;

const key = (h: number[]) => `${h[0]}.${h[1]}`;
const headName = (h: number[]) => `L${h[0]}H${h[1]}`;

function parseHeads(s: string): number[][] | null {
  const parts = s.split(/[\s,;]+/).filter(Boolean);
  if (!parts.length) return null;
  return parts.map((p) => {
    const m = p.match(/^L?(\d+)[.:H](\d+)$/i);
    if (!m) throw new Error(`Cannot read head "${p}"; use L9H6 or 9.6`);
    return [Number(m[1]), Number(m[2])];
  });
}

export default function Circuits() {
  const { model, params, navigate } = useApp();
  const [name, setName] = useState("Circuit candidates: capital of France vs Italy");
  const [clean, setClean] = useState("The capital of France is");
  const [corrupt, setCorrupt] = useState("The capital of Italy is");
  const [target, setTarget] = useState(" Paris");
  const [alternative, setAlternative] = useState(" Rome");
  const [headsText, setHeadsText] = useState("");
  const [topHeads, setTopHeads] = useState(6);
  const [maxEdges, setMaxEdges] = useState(12);
  const [jointMode, setJointMode] = useState<"patch" | "zero">("patch");
  const [job, setJob] = useState<JobSummary | null>(null);
  const [experiment, setExperiment] = useState<Experiment | null>(null);
  const [run, setRun] = useState<Run | null>(null);
  const [map, setMap] = useState<keyof typeof MAPS>("head_delta");
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const [noteTarget, setNoteTarget] = useState<AnnotationTarget>(null);
  const [error, setError] = useState<unknown>(null);

  const s = run?.summary as unknown as CircuitSummary | undefined;

  const loadExperiment = async (eid: string) => {
    const e = await api.get<Experiment>(`/experiments/${eid}`);
    setExperiment(e);
    const c = e.configuration as unknown as Record<string, unknown>;
    setName(String(c.name));
    setClean(String(c.clean_prompt ?? ""));
    setCorrupt(String(c.corrupt_prompt ?? ""));
    setTarget(String(c.target ?? ""));
    setAlternative(String(c.alternative ?? ""));
    setHeadsText(((c.heads as number[][] | null) ?? []).map(headName).join(", "));
    setTopHeads(Number(c.top_heads ?? 6));
    setMaxEdges(Number(c.max_edges ?? 12));
    setJointMode((c.joint_mode as "patch" | "zero") ?? "patch");
    if (e.runs?.length) {
      const r = await api.get<Run>(`/runs/${e.runs[0].id}`);
      setRun(r);
      const sum = r.summary as unknown as CircuitSummary;
      setPicked(new Set(sum.heads.map(key)));
    }
  };

  const expParam = params.get("experiment");
  useEffect(() => {
    if (expParam) loadExperiment(expParam).catch(setError);
  }, [expParam]);

  const start = async (heads: number[][] | null) => {
    setError(null);
    setRun(null);
    try {
      const config = {
        name, kind: "circuit", model, seed: 0, prepend_bos: true, top_k: 10,
        clean_prompt: clean, corrupt_prompt: corrupt, target, alternative,
        hook: "z", heads, top_heads: topHeads, max_edges: maxEdges, joint_mode: jointMode,
      };
      const exp = await api.post<Experiment>("/experiments", config);
      setExperiment(exp);
      const j = await api.post<JobSummary>(`/experiments/${exp.id}/run`);
      setJob(j);
      const done = await runJob(j.id, setJob);
      if (done.status === "completed") navigate("circuits", { experiment: exp.id });
      else setExperiment(await api.get<Experiment>(`/experiments/${exp.id}`));
    } catch (e) {
      setError(e);
    }
  };

  const runFromForm = () => {
    try {
      start(parseHeads(headsText));
    } catch (e) {
      setError(e);
    }
  };

  const togglePick = (h: number[]) =>
    setPicked((prev) => {
      const next = new Set(prev);
      if (next.has(key(h))) next.delete(key(h));
      else next.add(key(h));
      return next;
    });
  const pickedHeads = [...picked].map((k) => k.split(".").map(Number)).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const diff = new Set((s?.alignment ?? []).filter((a) => a.differs).map((a) => a.position));
  const sameAsRun = s && pickedHeads.map(key).join() === [...s.heads].sort((a, b) => a[0] - b[0] || a[1] - b[1]).map(key).join();

  return (
    <>
      <h1>Circuit exploration</h1>
      <p className="lede">
        Find candidate heads and paths for a behaviour, then test hypotheses with explicit interventions:
        patch a set of heads together, see what each contributes within the set, and patch individual
        sender → receiver paths. Anatomica proposes candidates; it does not declare circuits.
      </p>

      <div className="panel stack">
        <div className="row">
          <label style={{ flex: 1 }}>
            Name
            <input value={name} onChange={(e) => setName(e.target.value)} />
          </label>
          <label>
            Model
            <input className="mono" value={model} readOnly />
          </label>
        </div>
        <div className="grid2">
          <label>
            Clean prompt
            <textarea value={clean} onChange={(e) => setClean(e.target.value)} />
          </label>
          <label>
            Corrupted prompt
            <textarea value={corrupt} onChange={(e) => setCorrupt(e.target.value)} />
          </label>
        </div>
        <div className="row">
          <label>
            Target token
            <input className="mono" value={target} onChange={(e) => setTarget(e.target.value)} />
          </label>
          <label>
            Alternative token
            <input className="mono" value={alternative} onChange={(e) => setAlternative(e.target.value)} />
          </label>
          <label>
            Heads to study (blank = top by effect)
            <input className="mono" value={headsText} onChange={(e) => setHeadsText(e.target.value)} placeholder="L9H6, L10H0" style={{ width: 200 }} />
          </label>
          <label>
            Top heads
            <input type="number" min={1} max={32} value={topHeads} onChange={(e) => setTopHeads(Number(e.target.value))} style={{ width: 80 }} />
          </label>
          <label>
            Max paths
            <input type="number" min={0} max={64} value={maxEdges} onChange={(e) => setMaxEdges(Number(e.target.value))} style={{ width: 80 }} />
          </label>
          <label>
            Joint intervention
            <select value={jointMode} onChange={(e) => setJointMode(e.target.value as "patch" | "zero")}>
              <option value="patch">patch clean → corrupted</option>
              <option value="zero">zero-ablate in clean run</option>
            </select>
          </label>
        </div>
        <div className="row">
          <button onClick={runFromForm} disabled={job?.status === "running" || job?.status === "queued"}>Find candidates</button>
        </div>
        <ErrorBox error={error} />
      </div>

      <div style={{ marginTop: 14 }}>
        <JobProgress job={job} onCancel={() => job && api.post(`/jobs/${job.id}/cancel`)} />
      </div>
      {experiment?.status === "failed" && experiment.error && <ErrorBox error={experiment.error} />}

      {run && s && (
        <>
          <div className="notice" role="note">{s.caveat}</div>

          <h2>Prompt pair</h2>
          <div className="panel">
            <div className="row" style={{ gap: 32 }}>
              <Metric label="clean metric" value={s.source_metric} />
              <Metric label="corrupted metric" value={s.base_metric} />
              <Metric label="clean − corrupted gap" value={s.source_metric - s.base_metric} />
              <div className="muted mono" style={{ fontSize: 12 }}>
                metric = logit({showToken(s.target.text)}) − logit({showToken(s.alternative.text)})<br />
                run {run.id}{run.timing ? ` · ${run.timing.seconds}s` : ""}
              </div>
            </div>
            <div style={{ marginTop: 8 }}><TokenStrip tokens={s.tokens} diff={diff} /></div>
          </div>

          <h2>Head map</h2>
          <div className="panel">
            <div className="row" role="radiogroup" aria-label="Head map">
              {(Object.keys(MAPS) as (keyof typeof MAPS)[]).map((m) => (
                <label key={m} style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
                  <input type="radio" name="map" checked={map === m} onChange={() => setMap(m)} /> {MAPS[m]}
                </label>
              ))}
            </div>
            <p className="muted" style={{ fontSize: 12 }}>Click a cell (or focus it and press Enter) to add or remove that head from the selection; ● marks selected heads.</p>
            <Heatmap
              ariaLabel={MAPS[map]}
              values={s[map]}
              rowLabels={Array.from({ length: s.n_layers }, (_, l) => `L${l}`)}
              colLabels={Array.from({ length: s.n_heads }, (_, h) => `H${h}`)}
              palette="diverging"
              cellSize={44}
              cellText={(r, c) => (picked.has(`${r}.${c}`) ? "●" : undefined)}
              onSelect={(r, c) => togglePick([r, c])}
              formatValue={(v) => fmt(v)}
            />
            <div className="row" style={{ marginTop: 10, alignItems: "center" }}>
              <span className="muted">Selected ({pickedHeads.length}):</span>
              <span className="mono">{pickedHeads.map(headName).join(", ") || "none"}</span>
              <button disabled={!pickedHeads.length || !!sameAsRun || job?.status === "running"}
                onClick={() => start(pickedHeads)}>
                Test these heads
              </button>
              {pickedHeads.length > 0 && (
                <button className="secondary" onClick={() => setNoteTarget({ kind: "heads", heads: pickedHeads })}>Annotate selection</button>
              )}
            </div>
          </div>

          <div className="grid2" style={{ marginTop: 14 }}>
            <div className="panel">
              <h3>Joint intervention · {s.joint.mode === "patch" ? "patch clean → corrupted" : "zero-ablate in clean run"}</h3>
              <p className="muted" style={{ fontSize: 12, marginTop: 0 }}>Heads ({s.selection}): <span className="mono">{s.heads.map(headName).join(", ")}</span></p>
              <div className="row" style={{ gap: 28 }}>
                <Metric label="unmodified" value={s.joint.base_metric} />
                <Metric label="all selected heads" value={s.joint.joint_metric} />
                <Metric label="joint Δ" value={s.joint.joint_delta} />
              </div>
              <table style={{ marginTop: 10 }}>
                <thead>
                  <tr><th>left out</th><th className="num">metric</th><th className="num">joint − leave-one-out</th><th /></tr>
                </thead>
                <tbody>
                  {s.joint.leave_one_out.map((r) => (
                    <tr key={key(r.head)}>
                      <td className="mono">{headName(r.head)}</td>
                      <td className="num">{r.metric.toFixed(4)}</td>
                      <td className="num">{fmt(r.contribution_within_set)}</td>
                      <td><button className="secondary" onClick={() => setNoteTarget({ kind: "head", layer: r.head[0], head: r.head[1] })}>Note</button></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="panel">
              <h3>Candidate paths</h3>
              <p className="muted" style={{ fontSize: 12, marginTop: 0 }}>
                Ranked by weight composition score (descriptive), each tested by patching only the direct
                sender → receiver path from the clean run into the corrupted run.
              </p>
              <PathGraph heads={s.heads} edges={s.edges} nLayers={s.n_layers}
                onSelectHead={(h) => setNoteTarget({ kind: "head", layer: h[0], head: h[1] })}
                onSelectEdge={(e) => setNoteTarget({ kind: "edge", sender: e.sender, receiver: e.receiver, channel: e.channel })} />
            </div>
          </div>

          <div className="panel" style={{ marginTop: 14 }}>
            <table>
              <thead>
                <tr>
                  <th>sender</th><th>receiver</th><th>channel</th>
                  <th className="num">composition</th><th className="num">path metric</th><th className="num">path Δ</th><th />
                </tr>
              </thead>
              <tbody>
                {s.edges.length === 0 && (
                  <tr><td colSpan={7} className="muted">No candidate paths: selected heads need at least two different layers.</td></tr>
                )}
                {s.edges.map((e, i) => (
                  <tr key={i}>
                    <td className="mono">{headName(e.sender)}</td>
                    <td className="mono">{headName(e.receiver)}</td>
                    <td className="mono">{e.channel}</td>
                    <td className="num">{e.composition.toFixed(3)}</td>
                    <td className="num">{e.path_metric.toFixed(4)}</td>
                    <td className="num">{fmt(e.path_delta)}</td>
                    <td>
                      <button className="secondary" onClick={() => setNoteTarget({ kind: "edge", sender: e.sender, receiver: e.receiver, channel: e.channel })}>Note</button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div style={{ marginTop: 14 }}>
            <Annotations experimentId={run.experiment_id} runId={run.id} target={noteTarget} onClearTarget={() => setNoteTarget(null)} />
          </div>
        </>
      )}
    </>
  );
}
