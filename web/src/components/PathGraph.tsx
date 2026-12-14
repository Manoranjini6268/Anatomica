import { colorFor } from "./Heatmap";

export interface Edge {
  sender: number[];
  receiver: number[];
  channel: "q" | "k" | "v";
  composition: number;
  path_delta?: number;
}

const CHANNEL_DASH: Record<string, string> = { q: "", k: "6 3", v: "2 3" };

/**
 * Candidate paths between selected heads, laid out by layer. Edge width and colour encode the
 * measured path-patching delta (blue negative, orange positive); dash encodes the channel.
 */
export function PathGraph({
  heads, edges, nLayers, onSelectHead, onSelectEdge,
}: {
  heads: number[][];
  edges: Edge[];
  nLayers: number;
  onSelectHead?: (h: number[]) => void;
  onSelectEdge?: (e: Edge) => void;
}) {
  const layers = [...new Set(heads.map((h) => h[0]))].sort((a, b) => a - b);
  const colW = 130;
  const rowH = 54;
  const byLayer = new Map(layers.map((l) => [l, heads.filter((h) => h[0] === l).sort((a, b) => a[1] - b[1])]));
  const maxRows = Math.max(1, ...[...byLayer.values()].map((v) => v.length));
  const width = Math.max(320, layers.length * colW + 40);
  // Stagger alternate layers so edges between collinear nodes stay distinguishable.
  const stagger = rowH * 0.6;
  const height = maxRows * rowH + 70 + stagger;
  const pos = new Map<string, [number, number]>();
  layers.forEach((l, i) => {
    const col = byLayer.get(l)!;
    col.forEach((h, j) => {
      const y = 40 + (j + (maxRows - col.length) / 2) * rowH + rowH / 2 + (i % 2 ? stagger : 0);
      pos.set(`${h[0]}.${h[1]}`, [40 + i * colW + colW / 2 - 20, y]);
    });
  });
  const lim = Math.max(1e-9, ...edges.map((e) => Math.abs(e.path_delta ?? 0)));

  if (!heads.length) return <p className="muted">No heads selected.</p>;
  return (
    <svg viewBox={`0 0 ${width} ${height}`} width="100%" role="img"
      aria-label={`Candidate paths among ${heads.length} heads across ${nLayers} layers`}
      style={{ maxWidth: width, display: "block" }}>
      {layers.map((l, i) => (
        <text key={l} x={40 + i * colW + colW / 2 - 20} y={20} textAnchor="middle" className="graph-layer">layer {l}</text>
      ))}
      {edges.map((e, i) => {
        const a = pos.get(`${e.sender[0]}.${e.sender[1]}`);
        const b = pos.get(`${e.receiver[0]}.${e.receiver[1]}`);
        if (!a || !b) return null;
        const d = e.path_delta ?? 0;
        const w = 1 + 6 * (Math.abs(d) / lim);
        const mx = (a[0] + b[0]) / 2;
        const bend = { q: -18, k: 0, v: 18 }[e.channel];
        return (
          <path key={i} d={`M${a[0] + 22},${a[1]} Q${mx},${(a[1] + b[1]) / 2 + bend} ${b[0] - 22},${b[1]}`}
            fill="none" stroke={colorFor(d, "diverging", lim) ?? "#555"} strokeWidth={w}
            strokeDasharray={CHANNEL_DASH[e.channel]} opacity={0.9} tabIndex={0} role="button"
            aria-label={`L${e.sender[0]}H${e.sender[1]} to L${e.receiver[0]}H${e.receiver[1]} ${e.channel}, path delta ${d.toFixed(4)}`}
            onClick={() => onSelectEdge?.(e)} onKeyDown={(ev) => ev.key === "Enter" && onSelectEdge?.(e)}
            style={{ cursor: onSelectEdge ? "pointer" : undefined }}>
            <title>{`L${e.sender[0]}H${e.sender[1]} → L${e.receiver[0]}H${e.receiver[1]} via ${e.channel}\npath Δ ${d.toFixed(4)} · composition ${e.composition.toFixed(3)}`}</title>
          </path>
        );
      })}
      {heads.map((h) => {
        const p = pos.get(`${h[0]}.${h[1]}`)!;
        return (
          <g key={`${h[0]}.${h[1]}`} transform={`translate(${p[0]},${p[1]})`} tabIndex={0} role="button"
            aria-label={`Head L${h[0]}H${h[1]}`} onClick={() => onSelectHead?.(h)}
            onKeyDown={(ev) => ev.key === "Enter" && onSelectHead?.(h)} style={{ cursor: onSelectHead ? "pointer" : undefined }}>
            <rect x={-22} y={-13} width={44} height={26} rx={5} className="graph-node" />
            <text textAnchor="middle" dy="0.35em" className="graph-label">L{h[0]}H{h[1]}</text>
          </g>
        );
      })}
      <g transform={`translate(10,${height - 12})`} className="graph-legend">
        <text x={0} y={0}>solid = query · dashed = key · dotted = value · width/colour = path Δ</text>
      </g>
    </svg>
  );
}
