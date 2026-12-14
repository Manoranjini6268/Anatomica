import { useEffect, useRef, useState } from "react";

export type Palette = "diverging" | "sequential";

// Colour-blind-safe stops. Diverging: blue (negative) -> neutral grey (zero) -> orange (positive).
const DIVERGING: [number, number, number][] = [
  [33, 102, 172],
  [103, 169, 207],
  [70, 74, 82],
  [244, 165, 130],
  [214, 96, 77],
];
// Sequential (viridis-like) for probabilities.
const SEQUENTIAL: [number, number, number][] = [
  [30, 31, 38],
  [59, 82, 139],
  [33, 145, 140],
  [94, 201, 98],
  [253, 231, 37],
];

function lerpStops(stops: [number, number, number][], t: number): string {
  const x = Math.min(1, Math.max(0, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  const c = stops[i].map((v, k) => Math.round(v + (stops[i + 1][k] - v) * f));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

export function colorFor(value: number | null, palette: Palette, limit: number): string | null {
  if (value === null || Number.isNaN(value)) return null;
  if (palette === "diverging") {
    const lim = limit || 1;
    return lerpStops(DIVERGING, 0.5 + value / (2 * lim));
  }
  return lerpStops(SEQUENTIAL, value / (limit || 1));
}

export interface HeatmapProps {
  values: (number | null)[][];
  rowLabels: string[];
  colLabels: string[];
  palette: Palette;
  limit?: number; // symmetric bound for diverging; max for sequential
  cellText?: (r: number, c: number) => string | undefined;
  selected?: [number, number] | null;
  onSelect?: (r: number, c: number) => void;
  formatValue?: (v: number) => string;
  ariaLabel: string;
  cellSize?: number;
}

/** Canvas heatmap with hover values, keyboard navigation and explicit n/a hatching. */
export function Heatmap(props: HeatmapProps) {
  const {
    values, rowLabels, colLabels, palette, cellText, selected, onSelect,
    formatValue = (v) => v.toFixed(4), ariaLabel,
  } = props;
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<[number, number] | null>(null);
  const [focus, setFocus] = useState<[number, number]>(selected ?? [0, 0]);
  const nRows = values.length;
  const nCols = nRows ? values[0].length : 0;
  const flat = values.flat().filter((v): v is number => v !== null && !Number.isNaN(v));
  const limit =
    props.limit ??
    (palette === "diverging"
      ? Math.max(1e-9, ...flat.map((v) => Math.abs(v)))
      : Math.max(1e-9, ...flat));
  const cw = Math.max(18, Math.min(props.cellSize ?? 56, Math.floor(900 / Math.max(1, nCols))));
  const ch = Math.max(16, Math.min(28, Math.floor(420 / Math.max(1, nRows))));
  const left = 150;
  const top = 64;
  const width = left + nCols * cw + 4;
  const height = top + nRows * ch + 4;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    const ctx = canvas.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
    ctx.textBaseline = "middle";

    // Column labels (rotated)
    ctx.fillStyle = "#aab0bb";
    colLabels.forEach((label, c) => {
      ctx.save();
      ctx.translate(left + c * cw + cw / 2, top - 6);
      ctx.rotate(-Math.PI / 4);
      ctx.fillText(label.length > 12 ? label.slice(0, 11) + "…" : label, 0, 0);
      ctx.restore();
    });
    rowLabels.forEach((label, r) => {
      ctx.fillStyle = "#aab0bb";
      ctx.textAlign = "right";
      ctx.fillText(label, left - 8, top + r * ch + ch / 2);
      ctx.textAlign = "left";
    });

    for (let r = 0; r < nRows; r++) {
      for (let c = 0; c < nCols; c++) {
        const x = left + c * cw;
        const y = top + r * ch;
        const v = values[r][c];
        const color = colorFor(v, palette, limit);
        if (color === null) {
          // Unavailable data: hatched, never confused with zero.
          ctx.fillStyle = "#15161a";
          ctx.fillRect(x, y, cw - 1, ch - 1);
          ctx.save();
          ctx.beginPath();
          ctx.rect(x, y, cw - 1, ch - 1);
          ctx.clip(); // keep the hatching inside this cell
          ctx.strokeStyle = "#3a3d45";
          ctx.beginPath();
          for (let k = -ch; k < cw; k += 6) {
            ctx.moveTo(x + k, y + ch - 1);
            ctx.lineTo(x + k + ch, y);
          }
          ctx.stroke();
          ctx.restore();
        } else {
          ctx.fillStyle = color;
          ctx.fillRect(x, y, cw - 1, ch - 1);
        }
        const text = cellText?.(r, c);
        if (text && cw >= 34) {
          ctx.fillStyle = "#f5f6f8";
          ctx.textAlign = "center";
          ctx.fillText(text.length > 7 ? text.slice(0, 6) + "…" : text, x + cw / 2, y + ch / 2);
          ctx.textAlign = "left";
        }
      }
    }
    const mark = (cell: [number, number] | null | undefined, style: string, lw: number) => {
      if (!cell) return;
      ctx.strokeStyle = style;
      ctx.lineWidth = lw;
      ctx.strokeRect(left + cell[1] * cw + 0.5, top + cell[0] * ch + 0.5, cw - 2, ch - 2);
      ctx.lineWidth = 1;
    };
    mark(focus, "#8fb8ff", 1.5);
    mark(selected, "#ffffff", 2);
  }, [values, rowLabels, colLabels, palette, limit, cellText, selected, focus, width, height, nRows, nCols, cw, ch]);

  const cellAt = (e: React.MouseEvent): [number, number] | null => {
    const rect = (e.target as HTMLCanvasElement).getBoundingClientRect();
    const c = Math.floor((e.clientX - rect.left - left) / cw);
    const r = Math.floor((e.clientY - rect.top - top) / ch);
    return r >= 0 && r < nRows && c >= 0 && c < nCols ? [r, c] : null;
  };

  const onKey = (e: React.KeyboardEvent) => {
    const [r, c] = focus;
    const moves: Record<string, [number, number]> = {
      ArrowUp: [Math.max(0, r - 1), c],
      ArrowDown: [Math.min(nRows - 1, r + 1), c],
      ArrowLeft: [r, Math.max(0, c - 1)],
      ArrowRight: [r, Math.min(nCols - 1, c + 1)],
    };
    if (moves[e.key]) {
      e.preventDefault();
      setFocus(moves[e.key]);
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      onSelect?.(r, c);
    }
  };

  const info = hover ?? focus;
  const infoValue = nRows && info ? values[info[0]]?.[info[1]] : null;

  return (
    <div className="heatmap">
      <canvas
        ref={canvasRef}
        tabIndex={0}
        role="grid"
        aria-label={`${ariaLabel}. Use arrow keys to move and Enter to select a cell.`}
        onMouseMove={(e) => setHover(cellAt(e))}
        onMouseLeave={() => setHover(null)}
        onClick={(e) => {
          const cell = cellAt(e);
          if (cell) {
            setFocus(cell);
            onSelect?.(cell[0], cell[1]);
          }
        }}
        onKeyDown={onKey}
      />
      <div className="heatmap-info mono" aria-live="polite">
        {info && nRows ? (
          <>
            {rowLabels[info[0]]} · {colLabels[info[1]]} ·{" "}
            {infoValue === null || infoValue === undefined ? "n/a (not computed)" : formatValue(infoValue)}
            {cellText?.(info[0], info[1]) ? ` · ${cellText(info[0], info[1])}` : ""}
          </>
        ) : (
          "—"
        )}
      </div>
      <Legend palette={palette} limit={limit} formatValue={formatValue} />
    </div>
  );
}

function Legend({ palette, limit, formatValue }: { palette: Palette; limit: number; formatValue: (v: number) => string }) {
  const stops = Array.from({ length: 24 }, (_, i) => i / 23);
  const lo = palette === "diverging" ? -limit : 0;
  return (
    <div className="legend mono">
      <span>{formatValue(lo)}</span>
      <span className="legend-bar">
        {stops.map((t) => (
          <i key={t} style={{ background: colorFor(lo + t * (limit - lo), palette, limit) ?? "" }} />
        ))}
      </span>
      <span>{formatValue(limit)}</span>
      {palette === "diverging" && <span className="muted">grey = 0</span>}
      <span className="legend-na" /> <span className="muted">n/a</span>
    </div>
  );
}
