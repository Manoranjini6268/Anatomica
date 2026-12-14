import { useEffect, useMemo, useState } from "react";
import {
  api, fmt, runJob, showToken, API_BASE,
  type Experiment, type ExperimentConfig, type JobSummary, type Run, type Tensor, type TokenInfo, type TopK,
} from "../api";
import { useApp } from "../App";
import { Heatmap } from "../components/Heatmap";
import { ErrorBox, JobProgress, Metric, TokenStrip, TopKTable } from "../components/common";

const HOOK_NAMES: Record<string, string> = {
  resid_pre: "blocks.{L}.hook_resid_pre",
  attn_out: "blocks.{L}.hook_attn_out",
  mlp_out: "blocks.{L}.hook_mlp_out",
  z: "blocks.{L}.attn.hook_z",
};

const DEFAULTS: ExperimentConfig = {
  name: "Capital of France: resid_pre patching",
  kind: "patching",
  model: "gpt2-small",
  seed: 0,
  prepend_bos: true,
  top_k: 10,
  clean_prompt: "The capital of France is",
  corrupt_prompt: "The capital of Italy is",
  prompt: "The capital of France is",
  target: " Paris",
  alternative: " Rome",
  hook: "resid_pre",
  layers: null,
  columns: null,
};

function parseList(s: string): number[] | null {
  const t = s.trim();
  if (!t) return null;
  const out: number[] = [];
  for (const part of t.split(",")) {
    const [a, b] = part.split("-").map((x) => Number(x.trim()));
    if (Number.isNaN(a)) continue;
    if (b !== undefined && !Number.isNaN(b)) for (let i = a; i <= b; i++) out.push(i);
    else out.push(a);
  }
  return out;
}

/** Token at a position in the patched run, plus the clean token patched in when they differ. */
function positionLabel(s: { tokens: TokenInfo[]; source_tokens: TokenInfo[] | null }, pos: number): string {
  const target = showToken(s.tokens[pos].text);
  const source = s.source_tokens?.[pos];
  return source && source.id !== s.tokens[pos].id ? `${target} ← ${showToken(source.text)}` : target;
}

interface CellDetail {
  layer: number;
  column: number;
  metric: number;
  delta: number;
  targetLogit: number;
  altLogit: number;
  top: TopK[];
}

export default function InterventionLab() {
  const { model, params, navigate } = useApp();
  const [cfg, setCfg] = useState<ExperimentConfig>({ ...DEFAULTS, model });
  const [layersText, setLayersText] = useState("");
  const [colsText, setColsText] = useState("");
  const [alignment, setAlignment] = useState<{ clean: TokenInfo[]; corrupt: TokenInfo[] } | null>(null);
  const [job, setJob] = useState<JobSummary | null>(null);
  const [experiment, setExperiment] = useState<Experiment | null>(null);
  const [run, setRun] = useState<Run | null>(null);
  const [arrays, setArrays] = useState<Record<string, number[][]>>({});
  const [selected, setSelected] = useState<[number, number] | null>(null);
  const [detail, setDetail] = useState<CellDetail | null>(null);
  const [error, setError] = useState<unknown>(null);

  const set = <K extends keyof ExperimentConfig>(k: K, v: ExperimentConfig[K]) => setCfg((c) => ({ ...c, [k]: v }));

  useEffect(() => {
    setCfg((c) => ({ ...c, model }));
  }, [model]);

  // Open an existing experiment from the Workspace (#/lab?experiment=...)
  const expParam = params.get("experiment");
  useEffect(() => {
    if (!expParam) return;
    api.get<Experiment>(`/experiments/${expParam}`).then((e) => {
      setExperiment(e);
      setCfg({ ...DEFAULTS, ...e.configuration });
      setLayersText(e.configuration.layers?.join(",") ?? "");
      setColsText(e.configuration.columns?.join(",") ?? "");
      if (e.runs?.length) loadRun(e.runs[0].id);
    }).catch(setError);
  }, [expParam]);

  const loadRun = async (rid: string) => {
    const r = await api.get<Run>(`/runs/${rid}`);
    setRun(r);
    setSelected(null);
    setDetail(null);
    if (r.summary.layers) {
      const names = ["delta", "metric", "target_logit", "alternative_logit"];
      const ts = await Promise.all(names.map((n) => api.get<Tensor>(`/runs/${rid}/tensor?name=${n}`)));
      setArrays(Object.fromEntries(names.map((n, i) => [n, ts[i].data as number[][]])));
    }
  };

  const checkAlignment = async () => {
    setError(null);
    try {
      const body = (prompt: string) => ({ model: cfg.model, prompt, prepend_bos: cfg.prepend_bos });
      if (cfg.kind === "patching") {
        const [a, b] = await Promise.all([
          api.post<{ tokens: TokenInfo[] }>("/tokenize", body(cfg.clean_prompt ?? "")),
          api.post<{ tokens: TokenInfo[] }>("/tokenize", body(cfg.corrupt_prompt ?? "")),
        ]);
        setAlignment({ clean: a.tokens, corrupt: b.tokens });
      } else {
        const a = await api.post<{ tokens: TokenInfo[] }>("/tokenize", body(cfg.prompt ?? ""));
        setAlignment({ clean: a.tokens, corrupt: a.tokens });
      }
    } catch (e) {
      setError(e);
    }
  };

  const start = async () => {
    setError(null);
    setRun(null);
    setArrays({});
    try {
      const config: ExperimentConfig = {
        ...cfg,
        layers: parseList(layersText),
        columns: parseList(colsText),
        prompt: cfg.kind === "patching" ? null : cfg.prompt,
        clean_prompt: cfg.kind === "patching" ? cfg.clean_prompt : null,
        corrupt_prompt: cfg.kind === "patching" ? cfg.corrupt_prompt : null,
      };
      const exp = await api.post<Experiment>("/experiments", config);
      setExperiment(exp);
      navigate("lab", { experiment: exp.id });
      const j = await api.post<JobSummary>(`/experiments/${exp.id}/run`);
      setJob(j);
      const done = await runJob(j.id, setJob);
      const fresh = await api.get<Experiment>(`/experiments/${exp.id}`);
      setExperiment(fresh);
      if (done.status === "completed" && fresh.runs?.length) await loadRun(fresh.runs[0].id);
    } catch (e) {
      setError(e);
    }
  };

  const selectCell = async (r: number, c: number) => {
    if (!run) return;
    setSelected([r, c]);
    try {
      const [ids, logits, lse] = await Promise.all([
        api.get<Tensor>(`/runs/${run.id}/tensor?name=top_ids&layer=${r}`),
        api.get<Tensor>(`/runs/${run.id}/tensor?name=top_logits&layer=${r}`),
        api.get<Tensor>(`/runs/${run.id}/tensor?name=logsumexp&layer=${r}`),
      ]);
      const idRow = (ids.data as number[][])[c];
      const logitRow = (logits.data as number[][])[c];
      const logZ = (lse.data as number[])[c];
      const decoded = await api.post<{ tokens: string[] }>("/decode", {
        model: run.provenance.model_id, ids: idRow,
        device: run.provenance.device, dtype: run.provenance.dtype,
      });
      // Exact full-vocabulary probability: exp(logit - logsumexp over the whole vocabulary).
      setDetail({
        layer: run.summary.layers[r],
        column: run.summary.columns[c],
        metric: arrays.metric[r][c],
        delta: arrays.delta[r][c],
        targetLogit: arrays.target_logit[r][c],
        altLogit: arrays.alternative_logit[r][c],
        top: idRow.map((id, i) => ({ rank: i, id, text: decoded.tokens[i], logit: logitRow[i], prob: Math.exp(logitRow[i] - logZ) })),
      });
    } catch (e) {
      setError(e);
    }
  };

  const s = run?.summary;
  const diffSet = useMemo(
    () => new Set((s?.alignment ?? []).filter((a) => a.differs).map((a) => a.position)),
    [s],
  );
  const alignDiff = useMemo(() => {
    if (!alignment) return new Set<number>();
    return new Set(alignment.clean.filter((t, i) => alignment.corrupt[i]?.id !== t.id).map((t) => t.position));
  }, [alignment]);
  const isPatching = cfg.kind === "patching";

  return (
    <>
      <h1>Intervention lab</h1>
      <p className="lede">
        Patch one activation from the clean run into the corrupted run (or zero-ablate it) and measure the
        change in <span className="mono">logit(target) − logit(alternative)</span> at the final position. Raw
        deltas are shown; nothing is normalised by the clean/corrupt gap.
      </p>

      <div className="panel stack">
        <div className="row">
          <label style={{ flex: 1 }}>
            Name
            <input value={cfg.name} onChange={(e) => set("name", e.target.value)} />
          </label>
          <label>
            Kind
            <select value={cfg.kind} onChange={(e) => set("kind", e.target.value as ExperimentConfig["kind"])}>
              <option value="patching">activation patching</option>
              <option value="ablation">zero ablation</option>
              <option value="inspect">inspect (forward + lens)</option>
            </select>
          </label>
          <label>
            Model
            <input className="mono" value={cfg.model} readOnly title="Change the model in Workspace / Token lens" />
          </label>
          <label>
            Seed
            <input type="number" value={cfg.seed} onChange={(e) => set("seed", Number(e.target.value))} style={{ width: 80 }} />
          </label>
        </div>
        {isPatching ? (
          <div className="grid2">
            <label>
              Clean prompt (source of patched activations)
              <textarea value={cfg.clean_prompt ?? ""} onChange={(e) => set("clean_prompt", e.target.value)} />
            </label>
            <label>
              Corrupted prompt (run being patched)
              <textarea value={cfg.corrupt_prompt ?? ""} onChange={(e) => set("corrupt_prompt", e.target.value)} />
            </label>
          </div>
        ) : (
          <label>
            Prompt
            <textarea value={cfg.prompt ?? ""} onChange={(e) => set("prompt", e.target.value)} />
          </label>
        )}
        <div className="row">
          <label>
            Target token
            <input className="mono" value={cfg.target ?? ""} onChange={(e) => set("target", e.target.value)} />
          </label>
          <label>
            Alternative token
            <input className="mono" value={cfg.alternative ?? ""} onChange={(e) => set("alternative", e.target.value)} />
          </label>
          <label>
            Hook
            <select value={cfg.hook} onChange={(e) => set("hook", e.target.value as ExperimentConfig["hook"])}>
              <option value="resid_pre">resid_pre (layer × position)</option>
              <option value="attn_out">attn_out (layer × position)</option>
              <option value="mlp_out">mlp_out (layer × position)</option>
              <option value="z">head z (layer × head)</option>
            </select>
          </label>
          <label>
            Layers (blank = all, e.g. 0-5,8)
            <input className="mono" value={layersText} onChange={(e) => setLayersText(e.target.value)} style={{ width: 150 }} />
          </label>
          <label>
            {cfg.hook === "z" ? "Heads" : "Positions"} (blank = all)
            <input className="mono" value={colsText} onChange={(e) => setColsText(e.target.value)} style={{ width: 150 }} />
          </label>
        </div>
        <p className="muted" style={{ margin: 0, fontSize: 12 }}>
          Targets must be a single token. GPT-2 style tokenizers need the leading space (␣Paris).
        </p>
        <div className="row">
          <button className="secondary" onClick={checkAlignment}>Check token alignment</button>
          <button onClick={start} disabled={job?.status === "running" || job?.status === "queued"}>Run sweep</button>
        </div>
        {alignment && (
          <div className="stack">
            {alignment.clean.length !== alignment.corrupt.length && isPatching && (
              <div className="error">
                Clean has {alignment.clean.length} tokens, corrupted has {alignment.corrupt.length}. Patching needs a
                position-by-position alignment: rephrase so both tokenise to the same length.
              </div>
            )}
            <div><span className="muted">clean</span> <TokenStrip tokens={alignment.clean} diff={alignDiff} /></div>
            {isPatching && <div><span className="muted">corrupted</span> <TokenStrip tokens={alignment.corrupt} diff={alignDiff} /></div>}
          </div>
        )}
        <ErrorBox error={error} />
      </div>

      <div style={{ marginTop: 14 }}>
        <JobProgress job={job} onCancel={() => job && api.post(`/jobs/${job.id}/cancel`)} />
      </div>
      {experiment?.status === "failed" && experiment.error && <ErrorBox error={experiment.error} />}

      {run && s && s.layers && arrays.delta && (
        <>
          <h2>Result</h2>
          <div className="panel">
            <div className="row" style={{ gap: 32 }}>
              {s.source_metric !== null && <Metric label="clean metric" value={s.source_metric} />}
              <Metric label={isPatching ? "corrupted metric (baseline)" : "original metric (baseline)"} value={s.base_metric} />
              {s.source_metric !== null && <Metric label="clean − corrupted gap" value={s.source_metric - s.base_metric} />}
              <Metric label="min Δ" value={s.delta_min} />
              <Metric label="max Δ" value={s.delta_max} />
              <div className="muted mono" style={{ fontSize: 12 }}>
                {run.timing ? `${run.timing.seconds}s` : ""}<br />
                run {run.id}
              </div>
              <div className="row">
                <a href={`${API_BASE}/experiments/${run.experiment_id}/export?run_id=${run.id}`}>
                  <button className="secondary">Export bundle (.zip)</button>
                </a>
                <button className="secondary" onClick={() => api.post(`/experiments/${run.experiment_id}/pin`).then(() => navigate("compare", { a: run.id }))}>
                  Pin &amp; compare
                </button>
              </div>
            </div>
            {s.alignment && (
              <div style={{ marginTop: 10 }}>
                <span className="muted">corrupted tokens (differing positions outlined)</span>
                <TokenStrip tokens={s.tokens} diff={diffSet} />
              </div>
            )}
          </div>

          <h2>Δ logit difference per {s.column_kind === "head" ? "layer × head" : "layer × position"}</h2>
          <div className="panel">
            <Heatmap
              ariaLabel="Change in target minus alternative logit difference"
              values={arrays.delta}
              rowLabels={s.layers.map((l) => `L${l} ${cfg.hook}`)}
              colLabels={s.columns.map((c) => (s.column_kind === "head" ? `H${c}` : `${c} ${showToken(s.tokens[c].text)}`))}
              palette="diverging"
              selected={selected}
              onSelect={selectCell}
              formatValue={(v) => `Δ ${fmt(v)}`}
            />
          </div>

          <div className="grid2" style={{ marginTop: 14 }}>
            {detail ? (
              <div className="panel">
                <h3>Selected intervention</h3>
                <dl className="kv">
                  <dt>hook</dt><dd>{HOOK_NAMES[cfg.hook].replace("{L}", String(detail.layer))}</dd>
                  <dt>{s.column_kind}</dt>
                  <dd>
                    {detail.column}
                    {s.column_kind === "position" ? ` (${positionLabel(s, detail.column)})` : ""}
                  </dd>
                  <dt>source</dt><dd>{s.source_metric !== null ? "clean run activation" : "zeros (ablation)"}</dd>
                  <dt>metric</dt><dd>logit({showToken(s.target.text)}) − logit({showToken(s.alternative.text)}) @ final position</dd>
                </dl>
                <table style={{ marginTop: 10 }}>
                  <thead><tr><th /><th className="num">before</th><th className="num">after</th><th className="num">Δ</th></tr></thead>
                  <tbody>
                    <tr><td className="mono">logit {showToken(s.target.text)}</td><td className="num">{s.base_target_logit.toFixed(4)}</td><td className="num">{detail.targetLogit.toFixed(4)}</td><td className="num">{fmt(detail.targetLogit - s.base_target_logit)}</td></tr>
                    <tr><td className="mono">logit {showToken(s.alternative.text)}</td><td className="num">{s.base_alternative_logit.toFixed(4)}</td><td className="num">{detail.altLogit.toFixed(4)}</td><td className="num">{fmt(detail.altLogit - s.base_alternative_logit)}</td></tr>
                    <tr><td className="mono">metric</td><td className="num">{s.base_metric.toFixed(4)}</td><td className="num">{detail.metric.toFixed(4)}</td><td className="num">{fmt(detail.delta)}</td></tr>
                  </tbody>
                </table>
                <h3>Top-k after intervention</h3>
                <TopKTable rows={detail.top} />
              </div>
            ) : (
              <div className="panel muted">Click a cell (or focus the heatmap and press Enter) to see before/after logits and the intervention specification.</div>
            )}
            <div className="panel">
              <h3>Baseline top-k (unmodified {isPatching ? "corrupted" : ""} run)</h3>
              <TopKTable rows={s.base_top_k} />
              {s.source_top_k && (
                <>
                  <h3>Clean run top-k</h3>
                  <TopKTable rows={s.source_top_k} />
                </>
              )}
            </div>
          </div>

          <h2>Provenance</h2>
          <div className="panel">
            <dl className="kv">
              {["model_id", "repository", "revision", "model_hash", "tokenizer_hash", "device", "dtype", "seed"].map((k) => (
                <span key={k} style={{ display: "contents" }}><dt>{k}</dt><dd>{String(run.provenance[k])}</dd></span>
              ))}
              {Object.entries(run.provenance.environment).map(([k, v]) => (
                <span key={k} style={{ display: "contents" }}><dt>env.{k}</dt><dd>{String(v)}</dd></span>
              ))}
            </dl>
          </div>
        </>
      )}

      {run && s && !s.layers && (
        <div className="panel" style={{ marginTop: 14 }}>
          <h3>Inspect result</h3>
          <TokenStrip tokens={s.tokens} />
          <TopKTable rows={(s as unknown as { top_k: TopK[] }).top_k} />
        </div>
      )}
    </>
  );
}
