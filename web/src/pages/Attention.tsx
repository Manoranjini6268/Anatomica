import { useEffect, useState } from "react";
import { api, showToken, type TokenInfo } from "../api";
import { ModelPicker, useApp } from "../App";
import { Heatmap } from "../components/Heatmap";
import { ErrorBox } from "../components/common";

interface AttnResult {
  tokens: TokenInfo[];
  layer: number;
  head: number | null;
  n_heads: number;
  cached: boolean;
  pattern: number[][];
}

export default function Attention() {
  const { model, models } = useApp();
  const spec = models.find((m) => m.id === model);
  const [prompt, setPrompt] = useState("When John and Mary went to the store, John gave a drink to");
  const [layer, setLayer] = useState(0);
  const [head, setHead] = useState(0);
  const [res, setRes] = useState<AttnResult | null>(null);
  const [minPos, setMinPos] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [submitted, setSubmitted] = useState<string | null>(null);

  // Lazily fetch one head at a time; the worker caches the layer's patterns.
  useEffect(() => {
    if (submitted === null) return;
    let cancelled = false;
    setBusy(true);
    setError(null);
    api.post<AttnResult>("/attention", { model, prompt: submitted, layer, head })
      .then((r) => !cancelled && setRes(r))
      .catch((e) => !cancelled && setError(e))
      .finally(() => !cancelled && setBusy(false));
    return () => {
      cancelled = true;
    };
  }, [submitted, layer, head, model]);

  const nLayers = spec?.n_layers ?? 12;
  const nHeads = res?.n_heads ?? spec?.n_heads ?? 12;
  const tokens = res?.tokens ?? [];
  const visible = tokens.filter((t) => t.position >= minPos);
  const values = res
    ? visible.map((q) => visible.map((k) => (k.position > q.position ? null : res.pattern[q.position][k.position])))
    : [];

  return (
    <>
      <h1>Attention</h1>
      <p className="lede">
        Attention weights for one head, rows = query position, columns = key position. Future positions are
        causally masked and shown as n/a (hatched), never as zero. Attention describes where information is
        read from; it is not by itself evidence of what the model uses.
      </p>
      <div className="panel stack">
        <div className="row">
          <ModelPicker />
          <label style={{ flex: 1, minWidth: 300 }}>
            Prompt
            <textarea value={prompt} onChange={(e) => setPrompt(e.target.value)} />
          </label>
          <button onClick={() => setSubmitted(prompt)} disabled={busy || !prompt.trim()}>
            {busy ? "Loading…" : "Inspect"}
          </button>
        </div>
        <div className="row">
          <label>
            Layer
            <select value={layer} onChange={(e) => setLayer(Number(e.target.value))}>
              {Array.from({ length: nLayers }, (_, i) => <option key={i} value={i}>L{i}</option>)}
            </select>
          </label>
          <label>
            Hide positions before
            <input type="number" min={0} max={Math.max(0, tokens.length - 1)} value={minPos}
              onChange={(e) => setMinPos(Math.max(0, Number(e.target.value)))} style={{ width: 90 }} />
          </label>
        </div>
        <div>
          <h3>Head</h3>
          <div className="attn-heads" role="group" aria-label="Attention head">
            {Array.from({ length: nHeads }, (_, h) => (
              <button key={h} aria-pressed={h === head} onClick={() => setHead(h)}>L{layer}H{h}</button>
            ))}
          </div>
        </div>
        <ErrorBox error={error} />
      </div>

      {res && (
        <>
          <h2>
            L{res.layer}H{res.head} <span className="muted mono" style={{ fontSize: 12 }}>{res.cached ? "(from cache)" : ""}</span>
          </h2>
          <div className="panel">
            <Heatmap
              ariaLabel={`Attention pattern layer ${res.layer} head ${res.head}`}
              values={values}
              rowLabels={visible.map((t) => `q${t.position} ${showToken(t.text)}`)}
              colLabels={visible.map((t) => `k${t.position} ${showToken(t.text)}`)}
              palette="sequential"
              limit={1}
              cellSize={40}
              formatValue={(v) => v.toFixed(4)}
            />
          </div>
        </>
      )}
    </>
  );
}
