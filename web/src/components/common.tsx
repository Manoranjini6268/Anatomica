import { ApiError, type JobSummary, type TokenInfo, type TopK, fmt, showToken } from "../api";

export function ErrorBox({ error }: { error: unknown }) {
  if (!error) return null;
  if (error instanceof ApiError) {
    return (
      <div className="error" role="alert">
        <code>{error.body.code}</code> {error.body.message}
      </div>
    );
  }
  const e = error as { code?: string; message?: string };
  return (
    <div className="error" role="alert">
      {e.code && <code>{e.code}</code>} {e.message ?? String(error)}
    </div>
  );
}

export function JobProgress({ job, onCancel }: { job: JobSummary | null; onCancel?: () => void }) {
  if (!job) return null;
  const p = job.progress;
  const pct = p && p.total ? Math.round((100 * p.done) / p.total) : job.status === "completed" ? 100 : 0;
  const active = job.status === "queued" || job.status === "running";
  return (
    <div className="panel" aria-live="polite">
      <div className="row" style={{ justifyContent: "space-between", alignItems: "center" }}>
        <span>
          <span className={`badge ${job.status}`}>{job.status}</span>{" "}
          <span className="mono muted">
            job {job.id}
            {p ? ` · ${p.done}/${p.total} · ${p.message}` : ""}
          </span>
        </span>
        {active && onCancel && (
          <button className="secondary" onClick={onCancel}>
            Cancel
          </button>
        )}
      </div>
      <div className="progress" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
        <i style={{ width: `${pct}%` }} />
      </div>
      {job.error && <ErrorBox error={job.error} />}
    </div>
  );
}

export function TokenStrip({
  tokens, selected, onSelect, diff,
}: {
  tokens: TokenInfo[];
  selected?: number | null;
  onSelect?: (pos: number) => void;
  diff?: Set<number>;
}) {
  return (
    <div className="tokens" role="list" aria-label="Tokens">
      {tokens.map((t) => {
        const cls = `token${selected === t.position ? " selected" : ""}${diff?.has(t.position) ? " diff" : ""}`;
        const content = (
          <>
            {showToken(t.text)}
            <small>
              {t.position}:{t.id}
            </small>
          </>
        );
        return onSelect ? (
          <button key={t.position} className={cls} role="listitem" aria-pressed={selected === t.position}
            onClick={() => onSelect(t.position)}>
            {content}
          </button>
        ) : (
          <span key={t.position} className={cls} role="listitem">
            {content}
          </span>
        );
      })}
    </div>
  );
}

export function TopKTable({ rows, caption }: { rows: TopK[]; caption?: string }) {
  return (
    <table>
      {caption && <caption className="muted" style={{ textAlign: "left", fontSize: 12 }}>{caption}</caption>}
      <thead>
        <tr>
          <th>#</th>
          <th>token</th>
          <th className="num">id</th>
          <th className="num">logit</th>
          <th className="num">prob</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.rank}>
            <td className="mono muted">{r.rank + 1}</td>
            <td className="mono">{showToken(r.text)}</td>
            <td className="num">{r.id}</td>
            <td className="num">{r.logit.toFixed(4)}</td>
            <td className="num">{(r.prob * 100).toFixed(2)}%</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function Metric({ label, value }: { label: string; value: number | null | undefined }) {
  return (
    <div>
      <div className="muted" style={{ fontSize: 12 }}>{label}</div>
      <div className="mono" style={{ fontSize: 18 }}>{fmt(value)}</div>
    </div>
  );
}
