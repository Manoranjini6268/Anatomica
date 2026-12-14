import { useState } from "react";
import { api, showToken, type TokenInfo, type TopK } from "../api";
import { ModelPicker, useApp } from "../App";
import { Heatmap } from "../components/Heatmap";
import { ErrorBox, TokenStrip, TopKTable } from "../components/common";

interface LensResult {
  tokens: TokenInfo[];
  labels: string[];
  top_ids: number[][][];
  top_text: string[][][];
  top_probs: number[][][];
  top_logits: number[][][];
}

export default function TokenLens() {
  const { model } = useApp();
  const [prompt, setPrompt] = useState("The capital of France is");
  const [prependBos, setPrependBos] = useState(true);
  const [lens, setLens] = useState<LensResult | null>(null);
  const [forward, setForward] = useState<{ top_k: TopK[] } | null>(null);
  const [pos, setPos] = useState<number | null>(null);
  const [cell, setCell] = useState<[number, number] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      const body = { model, prompt, prepend_bos: prependBos, top_k: 10 };
      const [l, f] = await Promise.all([
        api.post<LensResult>("/logit-lens", { ...body, top_k: 5 }),
        api.post<{ top_k: TopK[] }>("/forward", body),
      ]);
      setLens(l);
      setForward(f);
      setPos(l.tokens.length - 1);
      setCell([l.labels.length - 1, l.tokens.length - 1]);
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  };

  const layerRow = cell && lens ? cell[0] : null;
  const selectedPos = cell ? cell[1] : pos;

  return (
    <>
      <h1>Token lens</h1>
      <p className="lede">
        Decodes the residual stream before every block (and after the last) through the final layer norm and
        unembedding. The last row is the model's actual output and agrees with the forward pass.
      </p>
      <div className="panel stack">
        <div className="row">
          <ModelPicker />
          <label style={{ flex: 1, minWidth: 300 }}>
            Prompt
            <textarea value={prompt} onChange={(e) => setPrompt(e.target.value)} />
          </label>
        </div>
        <div className="row">
          <label style={{ flexDirection: "row", alignItems: "center" }}>
            <input type="checkbox" checked={prependBos} onChange={(e) => setPrependBos(e.target.checked)} /> prepend BOS
          </label>
          <button onClick={run} disabled={busy || !prompt.trim()}>{busy ? "Running…" : "Run forward pass + lens"}</button>
        </div>
        <ErrorBox error={error} />
      </div>

      {lens && forward && (
        <>
          <h2>Tokens</h2>
          <div className="panel">
            <TokenStrip tokens={lens.tokens} selected={selectedPos}
              onSelect={(p) => { setPos(p); setCell([cell?.[0] ?? lens.labels.length - 1, p]); }} />
          </div>

          <h2>Top-1 prediction per layer × position</h2>
          <div className="panel">
            <Heatmap
              ariaLabel="Logit lens top-1 probability per layer and token position"
              values={lens.top_probs.map((row) => row.map((c) => c[0]))}
              rowLabels={lens.labels}
              colLabels={lens.tokens.map((t) => `${t.position} ${showToken(t.text)}`)}
              palette="sequential"
              limit={1}
              cellText={(r, c) => showToken(lens.top_text[r][c][0])}
              selected={cell}
              onSelect={(r, c) => { setCell([r, c]); setPos(c); }}
              formatValue={(v) => `p=${(v * 100).toFixed(2)}%`}
            />
          </div>

          <div className="grid2" style={{ marginTop: 14 }}>
            <div className="panel">
              <h3>Model output at position {lens.tokens.length - 1}</h3>
              <TopKTable rows={forward.top_k} />
            </div>
            {cell && layerRow !== null && (
              <div className="panel">
                <h3>{lens.labels[layerRow]} · position {cell[1]} ({showToken(lens.tokens[cell[1]].text)})</h3>
                <TopKTable
                  rows={lens.top_ids[layerRow][cell[1]].map((id, i) => ({
                    rank: i, id, text: lens.top_text[layerRow][cell[1]][i],
                    logit: lens.top_logits[layerRow][cell[1]][i], prob: lens.top_probs[layerRow][cell[1]][i],
                  }))}
                />
              </div>
            )}
          </div>
        </>
      )}
    </>
  );
}
