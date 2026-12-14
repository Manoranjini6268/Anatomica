import { useEffect, useState } from "react";
import { api } from "../api";
import { ErrorBox } from "./common";

export interface Annotation {
  id: string;
  experiment_id: string;
  run_id: string | null;
  label: "hypothesis" | "observation" | "question" | "todo";
  target: Record<string, unknown> | null;
  text: string;
  created_at: number;
}

export type AnnotationTarget = { kind: string; [k: string]: unknown } | null;

export function describeTarget(t: Record<string, unknown> | null): string {
  if (!t) return "experiment";
  if (t.kind === "head") return `head L${t.layer}H${t.head}`;
  if (t.kind === "edge") {
    const s = t.sender as number[];
    const r = t.receiver as number[];
    return `path L${s[0]}H${s[1]} → L${r[0]}H${r[1]} (${t.channel})`;
  }
  if (t.kind === "heads") return `heads ${(t.heads as number[][]).map((h) => `L${h[0]}H${h[1]}`).join(", ")}`;
  return JSON.stringify(t);
}

/** Human notes attached to an experiment, run, head or path. Never computed findings. */
export function Annotations({
  experimentId, runId, target, onClearTarget,
}: {
  experimentId: string;
  runId?: string | null;
  target: AnnotationTarget;
  onClearTarget?: () => void;
}) {
  const [notes, setNotes] = useState<Annotation[]>([]);
  const [text, setText] = useState("");
  const [label, setLabel] = useState<Annotation["label"]>("hypothesis");
  const [error, setError] = useState<unknown>(null);

  const load = () =>
    api.get<{ annotations: Annotation[] }>(`/experiments/${experimentId}/annotations`)
      .then((r) => setNotes(r.annotations))
      .catch(setError);

  useEffect(() => {
    load();
  }, [experimentId]);

  const add = async () => {
    setError(null);
    try {
      await api.post(`/experiments/${experimentId}/annotations`, { text, label, run_id: runId ?? null, target });
      setText("");
      onClearTarget?.();
      load();
    } catch (e) {
      setError(e);
    }
  };

  const remove = async (id: string) => {
    try {
      await api.del(`/annotations/${id}`);
      load();
    } catch (e) {
      setError(e);
    }
  };

  return (
    <div className="panel stack" aria-label="Annotations">
      <h3 style={{ margin: 0 }}>Experimental annotations</h3>
      <p className="muted" style={{ margin: 0, fontSize: 12 }}>
        Your notes. They are stored with the experiment and exported with it, and are always shown as
        human-written, never as results.
      </p>
      {notes.length > 0 && (
        <table>
          <tbody>
            {notes.map((n) => (
              <tr key={n.id}>
                <td><span className={`badge note-${n.label}`}>{n.label}</span></td>
                <td className="mono muted" style={{ whiteSpace: "nowrap" }}>{describeTarget(n.target)}</td>
                <td style={{ width: "100%" }}>{n.text}</td>
                <td>
                  <button className="secondary" aria-label={`Delete note: ${n.text}`} onClick={() => remove(n.id)}>✕</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <div className="row">
        <label>
          Label
          <select value={label} onChange={(e) => setLabel(e.target.value as Annotation["label"])}>
            <option value="hypothesis">hypothesis</option>
            <option value="observation">observation</option>
            <option value="question">question</option>
            <option value="todo">todo</option>
          </select>
        </label>
        <label style={{ flex: 1, minWidth: 260 }}>
          Note about {describeTarget(target)}
          <input value={text} onChange={(e) => setText(e.target.value)} placeholder="e.g. hypothesis: L9H6 copies the country token"
            onKeyDown={(e) => e.key === "Enter" && text.trim() && add()} />
        </label>
        {target && onClearTarget && (
          <button type="button" className="secondary" onClick={onClearTarget}>Attach to experiment</button>
        )}
        <button onClick={add} disabled={!text.trim()}>Add note</button>
      </div>
      <ErrorBox error={error} />
    </div>
  );
}
