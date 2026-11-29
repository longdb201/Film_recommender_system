/*
 * Small SVG/HTML charts following the data-viz spec:
 * single hue (blue) for magnitude, blue/red only for signed values around a
 * zero baseline, thin marks with 4px rounded data-ends, hairline grid, values
 * printed selectively, tooltips on hover/focus and a table view toggle.
 */
import { useMemo, useRef, useState } from "react";
import { fmtNum } from "../api.js";

export function ChartCard({ title, subtitle, children, table, actions }) {
  const [asTable, setAsTable] = useState(false);
  return (
    <figure className="card" style={{ margin: 0 }}>
      <div className="card-title chart-head">
        <div>
          <h3>{title}</h3>
          {subtitle && <figcaption className="muted small">{subtitle}</figcaption>}
        </div>
        <div className="row chart-actions">
          {actions}
          {table && (
            <button className="chart-toggle" onClick={() => setAsTable(!asTable)}>
              {asTable ? "Xem biểu đồ" : "Xem dạng bảng"}
            </button>
          )}
        </div>
      </div>
      {asTable && table ? <DataTable {...table} /> : children}
    </figure>
  );
}

export function DataTable({ columns, rows }) {
  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>{columns.map((c) => <th key={c.key} className={c.num ? "num" : ""}>{c.label}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>{columns.map((c) => <td key={c.key} className={c.num ? "num" : ""}>{c.format ? c.format(r[c.key], r) : r[c.key]}</td>)}</tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Horizontal bars (magnitude / ranking): one hue, value at the bar tip. */
export function HBarChart({ data, format = fmtNum, max }) {
  const top = max ?? Math.max(...data.map((d) => d.value), 1);
  return (
    <div className="hbars">
      {data.map((d) => {
        const pct = top > 0 ? (d.value / top) * 100 : 0;
        return (
          <div key={d.label} className="hbar" tabIndex={0} title={`${d.label}: ${format(d.value)}${d.hint ? ` · ${d.hint}` : ""}`}
            aria-label={`${d.label}: ${format(d.value)}`}>
            <span className="hbar-label">{d.label}</span>
            <span className="hbar-track">
              {/* Proportional within the track minus the room kept for the value label. */}
              <span className="hbar-fill" style={{ width: `calc((100% - 48px) * ${Math.max(pct, 0.5) / 100})` }} />
              <span className="hbar-value">{format(d.value)}</span>
            </span>
          </div>
        );
      })}
    </div>
  );
}

const fixed2 = (v) => Number(v).toLocaleString("vi-VN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

/** Signed values in [-1, 1] around a zero baseline (blue = positive, red = negative). */
export function DivergingBars({ data, format = fixed2, extra }) {
  return (
    <div className="dbars">
      {data.map((d) => {
        const v = Math.max(-1, Math.min(1, d.value));
        const width = `${Math.abs(v) * 50}%`;
        return (
          <div key={d.label} className="dbar" tabIndex={0} aria-label={`${d.label}: ${format(d.value)}`}
            title={`${d.label}: ${format(d.value)}`}>
            <span className="hbar-label">{d.label}</span>
            <span className="dbar-track">
              <span className="dbar-zero" />
              <span className={`dbar-fill ${v >= 0 ? "pos" : "neg"}`} style={{ width }} />
              <span className="dbar-value" style={v >= 0 ? { left: `calc(50% + ${Math.abs(v) * 50}% + 6px)` }
                : { right: `calc(50% + ${Math.abs(v) * 50}% + 6px)` }}>{format(d.value)}</span>
            </span>
            <span>{extra ? extra(d) : null}</span>
          </div>
        );
      })}
    </div>
  );
}

function niceMax(value) {
  if (value <= 0) return 1;
  const pow = 10 ** Math.floor(Math.log10(value));
  const n = value / pow;
  const step = n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10;
  return step * pow;
}

/** Single-series line over time with a soft area wash, crosshair and tooltip. */
export function LineChart({ points, height = 150, format = fmtNum, label = "" }) {
  const ref = useRef(null);
  const [hover, setHover] = useState(null);
  const width = 560;
  const pad = { l: 36, r: 16, t: 12, b: 24 };
  const top = niceMax(Math.max(...points.map((p) => p.y), 0));
  const geo = useMemo(() => {
    const iw = width - pad.l - pad.r;
    const ih = height - pad.t - pad.b;
    const x = (i) => pad.l + (points.length <= 1 ? iw / 2 : (i / (points.length - 1)) * iw);
    const y = (v) => pad.t + ih - (v / top) * ih;
    const line = points.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p.y).toFixed(1)}`).join("");
    const area = `${line}L${x(points.length - 1).toFixed(1)},${pad.t + ih}L${x(0).toFixed(1)},${pad.t + ih}Z`;
    return { x, y, line, area, ih };
  }, [points, height, top]);
  if (!points.length) return null;
  const last = points.length - 1;
  const onMove = (e) => {
    const rect = ref.current.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * width;
    const i = Math.round(((px - pad.l) / (width - pad.l - pad.r)) * (points.length - 1));
    setHover(Math.max(0, Math.min(last, i)));
  };
  const ticks = [0, top / 2, top];
  const xLabels = [0, Math.floor(last / 2), last];
  return (
    <div className="chart" onMouseLeave={() => setHover(null)}>
      <svg ref={ref} viewBox={`0 0 ${width} ${height}`} onMouseMove={onMove} role="img" aria-label={label}>
        {ticks.map((t) => (
          <g key={t}>
            <line className="grid-line" x1={pad.l} x2={width - pad.r} y1={geo.y(t)} y2={geo.y(t)} />
            <text x={pad.l - 6} y={geo.y(t) + 4} textAnchor="end">{fmtNum(t)}</text>
          </g>
        ))}
        <line className="axis-line" x1={pad.l} x2={width - pad.r} y1={pad.t + geo.ih} y2={pad.t + geo.ih} />
        {xLabels.map((i) => (
          <text key={i} x={geo.x(i)} y={height - 6} textAnchor={i === 0 ? "start" : i === last ? "end" : "middle"}>
            {points[i].label}
          </text>
        ))}
        <path className="series-area" d={geo.area} />
        <path className="series-line" d={geo.line} />
        <circle className="end-dot" cx={geo.x(last)} cy={geo.y(points[last].y)} r={4} />
        {hover !== null && (
          <>
            <line className="crosshair" x1={geo.x(hover)} x2={geo.x(hover)} y1={pad.t} y2={pad.t + geo.ih} />
            <circle className="end-dot" cx={geo.x(hover)} cy={geo.y(points[hover].y)} r={4} />
          </>
        )}
        <rect x={pad.l} y={pad.t} width={width - pad.l - pad.r} height={geo.ih} fill="transparent" />
      </svg>
      {hover !== null && (
        <div className="chart-tip" style={{ left: `${(geo.x(hover) / width) * 100}%`, top: `${(geo.y(points[hover].y) / height) * 100}%` }}>
          <b>{format(points[hover].y)}</b>
          <span>{points[hover].label}</span>
        </div>
      )}
    </div>
  );
}

function niceTicks(lo, hi, count = 4) {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / count;
  const pow = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * pow).find((s) => s >= raw) || raw;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(Number(v.toFixed(10)));
  return out;
}

/**
 * Points over ordered categorical positions (parameter values, n, k...).
 * series: [{ key, label, values: (number|null)[], low?, high?, color }] - colour is a CSS var
 * name (--series-1 ...); ≥ 2 series get a legend (line keys). Optional 95% CI band (low/high).
 * markers: { current, selected, muted: Set, notes: {index: text} } mark x positions (notes replace
 * the default "hiện tại"/"chọn" captions); refLines: [{ y, label }] are dashed and named in the
 * legend, never on the plot, so their labels cannot collide with the data.
 * Hover / focus + arrow keys move a crosshair that lists every series at that position.
 */
export function PointChart({ labels, series, height = 210, format = (v) => fmtNum(v), axisFormat, connect = true,
  includeZero = false, refLines = [], markers = {}, tooltipExtra, label = "", xTitle, tipLabels, mutedLabel = "bị loại" }) {
  const ref = useRef(null);
  const [hover, setHover] = useState(null);
  const width = 560;
  const pad = { l: 52, r: 18, t: 12, b: xTitle ? 54 : 34 };
  const n = labels.length;
  // Dense series (learning curves) draw the line only; dots stay on marked positions.
  const dotted = (i) => n <= 20 || i === markers.current || i === markers.selected;
  const iw = width - pad.l - pad.r;
  const ih = height - pad.t - pad.b;
  const all = [];
  series.forEach((s) => {
    s.values.forEach((v, i) => {
      if (v != null && Number.isFinite(v)) all.push(v);
      if (s.low?.[i] != null) all.push(s.low[i]);
      if (s.high?.[i] != null) all.push(s.high[i]);
    });
  });
  refLines.forEach((r) => all.push(r.y));
  if (includeZero) all.push(0);
  let lo = Math.min(...all);
  let hi = Math.max(...all);
  if (!Number.isFinite(lo)) { lo = 0; hi = 1; }
  if (hi - lo < 1e-12) { lo -= 1; hi += 1; }
  const span = hi - lo;
  lo -= span * 0.08;
  hi += span * 0.08;
  const ticks = niceTicks(lo, hi, 4).filter((t) => t >= lo && t <= hi);
  const x = (i) => pad.l + (n <= 1 ? iw / 2 : (i / (n - 1)) * iw);
  const y = (v) => pad.t + ih - ((v - lo) / (hi - lo)) * ih;
  const fmtAxis = axisFormat || format;
  const path = (vals) => {
    let d = "";
    let open = false;
    vals.forEach((v, i) => {
      if (v == null || !Number.isFinite(v)) { open = false; return; }
      d += `${open ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
      open = true;
    });
    return d;
  };
  const band = (s) => {
    const idx = s.values.map((_, i) => i).filter((i) => s.low?.[i] != null && s.high?.[i] != null);
    if (idx.length < 2) return null;
    const top = idx.map((i, k) => `${k ? "L" : "M"}${x(i).toFixed(1)},${y(s.high[i]).toFixed(1)}`).join("");
    const bottom = [...idx].reverse().map((i) => `L${x(i).toFixed(1)},${y(s.low[i]).toFixed(1)}`).join("");
    return `${top}${bottom}Z`;
  };
  const pick = (clientX) => {
    const rect = ref.current.getBoundingClientRect();
    const px = ((clientX - rect.left) / rect.width) * width;
    const i = n <= 1 ? 0 : Math.round(((px - pad.l) / iw) * (n - 1));
    setHover(Math.max(0, Math.min(n - 1, i)));
  };
  const onKey = (e) => {
    if (e.key === "ArrowRight") { e.preventDefault(); setHover((h) => (h == null ? 0 : Math.min(n - 1, h + 1))); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); setHover((h) => (h == null ? n - 1 : Math.max(0, h - 1))); }
    else if (e.key === "Escape") setHover(null);
  };
  const muted = markers.muted || new Set();
  const note = (i) => {
    if (markers.notes) return markers.notes[i] || "";
    if (i === markers.current && i === markers.selected) return "hiện tại · chọn";
    if (i === markers.current) return "hiện tại";
    return i === markers.selected ? "đề xuất" : "";
  };
  const tipLeft = hover == null ? 0 : (x(hover) / width) * 100;
  const legend = series.length > 1 || refLines.length > 0 || muted.size > 0;
  return (
    <div className="chart" onMouseLeave={() => setHover(null)}>
      {legend && (
        <div className="legend" style={{ marginBottom: 6 }}>
          {series.length > 1 && series.map((s) => (
            <span key={s.key}><i className="line-key" style={{ background: `var(${s.color})` }} />{s.label}</span>
          ))}
          {refLines.map((r) => <span key={`r-${r.label}`}><i className="ref-key" />{r.label}</span>)}
          {muted.size > 0 && <span><i className="dot-key" />{mutedLabel}</span>}
        </div>
      )}
      <svg ref={ref} viewBox={`0 0 ${width} ${height}`} role="img" aria-label={label} tabIndex={0}
        onMouseMove={(e) => pick(e.clientX)} onFocus={() => setHover((h) => (h == null ? markers.current ?? 0 : h))}
        onBlur={() => setHover(null)} onKeyDown={onKey}>
        {ticks.map((t) => (
          <g key={t}>
            <line className={Math.abs(t) < 1e-12 ? "axis-line" : "grid-line"} x1={pad.l} x2={width - pad.r} y1={y(t)} y2={y(t)} />
            <text x={pad.l - 6} y={y(t) + 4} textAnchor="end">{fmtAxis(t)}</text>
          </g>
        ))}
        {refLines.map((r) => (
          <line key={r.label} className="ref-line dashed" x1={pad.l} x2={width - pad.r} y1={y(r.y)} y2={y(r.y)} />
        ))}
        {labels.map((lab, i) => (
          <g key={`${lab}-${i}`}>
            <text x={x(i)} y={height - pad.b + 16} textAnchor="middle"
              className={i === markers.current || i === markers.selected ? "tick-strong" : muted.has(i) ? "tick-muted" : ""}>{lab}</text>
            {note(i) && (
              // Edge captions grow inwards so they are never clipped by the plot border.
              <text x={n > 1 && i === n - 1 ? x(i) + 8 : n > 1 && i === 0 ? x(i) - 8 : x(i)} y={height - pad.b + 29}
                textAnchor={n > 1 && i === n - 1 ? "end" : n > 1 && i === 0 ? "start" : "middle"} className="tick-note">{note(i)}</text>
            )}
          </g>
        ))}
        {xTitle && <text x={pad.l + iw / 2} y={height - 3} textAnchor="middle" className="axis-title">{xTitle}</text>}
        {series.map((s) => {
          const b = band(s);
          return b ? <path key={`b-${s.key}`} d={b} style={{ fill: `var(${s.color})`, opacity: 0.12 }} /> : null;
        })}
        {connect && series.map((s) => (
          <path key={`l-${s.key}`} d={path(s.values)} className="series-line" style={{ stroke: `var(${s.color})` }} />
        ))}
        {!connect && series.map((s) => s.values.map((v, i) => (s.low?.[i] != null && s.high?.[i] != null ? (
          <line key={`w-${s.key}-${i}`} x1={x(i)} x2={x(i)} y1={y(s.low[i])} y2={y(s.high[i])}
            style={{ stroke: `var(${s.color})`, strokeWidth: 1.5, opacity: 0.7 }} />
        ) : null)))}
        {series.map((s) => s.values.map((v, i) => (v == null || !Number.isFinite(v) || (connect && !dotted(i)) ? null : (
          <circle key={`d-${s.key}-${i}`} cx={x(i)} cy={y(v)} r={4} className="dot"
            style={{ fill: muted.has(i) ? "var(--muted)" : `var(${s.color})` }} />
        ))))}
        {hover != null && <line className="crosshair" x1={x(hover)} x2={x(hover)} y1={pad.t} y2={pad.t + ih} />}
        {hover != null && connect && !dotted(hover) && series.map((s) => (s.values[hover] == null ? null : (
          <circle key={`h-${s.key}`} cx={x(hover)} cy={y(s.values[hover])} r={4} className="dot" style={{ fill: `var(${s.color})` }} />
        )))}
        <rect x={pad.l - 10} y={pad.t} width={iw + 20} height={ih} fill="transparent" />
      </svg>
      {hover != null && (
        <div className="chart-tip" style={{ left: `${tipLeft}%`, top: 0, transform: `translate(${tipLeft > 70 ? "-100%" : tipLeft < 30 ? "0" : "-50%"}, -8px)` }}>
          <span className="tip-title">{(tipLabels || labels)[hover]}{note(hover) ? ` · ${note(hover)}` : ""}</span>
          {series.map((s) => (
            <div key={s.key} className="tip-row">
              <i className="line-key" style={{ background: `var(${s.color})` }} />
              <b>{s.values[hover] == null ? "—" : format(s.values[hover], s)}</b>
              <span>{s.label}{s.low?.[hover] != null ? ` (KTC 95% ${format(s.low[hover], s)} … ${format(s.high[hover], s)})` : ""}</span>
            </div>
          ))}
          {tooltipExtra && tooltipExtra(hover)}
        </div>
      )}
    </div>
  );
}

/**
 * Columns (histogram / magnitude per ordered bin), one hue, 4px rounded data-end.
 * data: [{ label, value, hint? }]; refs: [{ at (fractional bin index), label }] vertical reference lines.
 */
export function ColumnChart({ data, height = 200, format = fmtNum, refs = [], label = "", xTitle, labelEvery = 1 }) {
  const [hover, setHover] = useState(null);
  const width = 560;
  const pad = { l: 46, r: 12, t: 16, b: xTitle ? 44 : 30 };
  const iw = width - pad.l - pad.r;
  const ih = height - pad.t - pad.b;
  const top = niceMax(Math.max(...data.map((d) => d.value), 0));
  const slot = iw / Math.max(data.length, 1);
  const bw = Math.min(24, slot * 0.7);
  const x = (i) => pad.l + slot * i + slot / 2;
  const y = (v) => pad.t + ih - (v / top) * ih;
  const ticks = [0, top / 2, top];
  const maxIndex = data.reduce((best, d, i) => (d.value > data[best].value ? i : best), 0);
  const column = (cx, v) => {
    const h = Math.max(ih - (y(v) - pad.t), 0);
    if (h <= 0) return "";
    const r = Math.min(4, h, bw / 2);
    const x0 = cx - bw / 2;
    const yb = pad.t + ih;
    const yt = yb - h;
    return `M${x0},${yb}V${yt + r}Q${x0},${yt} ${x0 + r},${yt}H${x0 + bw - r}Q${x0 + bw},${yt} ${x0 + bw},${yt + r}V${yb}Z`;
  };
  return (
    <div className="chart" onMouseLeave={() => setHover(null)}>
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={label}>
        {ticks.map((t) => (
          <g key={t}>
            <line className={t === 0 ? "axis-line" : "grid-line"} x1={pad.l} x2={width - pad.r} y1={y(t)} y2={y(t)} />
            <text x={pad.l - 6} y={y(t) + 4} textAnchor="end">{format(t)}</text>
          </g>
        ))}
        {data.map((d, i) => (
          <g key={`${d.label}-${i}`} tabIndex={0} aria-label={`${d.label}: ${format(d.value)}`}
            onMouseEnter={() => setHover(i)} onFocus={() => setHover(i)} onBlur={() => setHover(null)}>
            <rect x={pad.l + slot * i} y={pad.t} width={slot} height={ih} fill="transparent" />
            <path d={column(x(i), d.value)} className={`column ${hover === i ? "on" : ""}`} />
            {i % labelEvery === 0 && <text x={x(i)} y={pad.t + ih + 16} textAnchor="middle">{d.label}</text>}
            {i === maxIndex && d.value > 0 && <text x={x(i)} y={y(d.value) - 5} textAnchor="middle" className="value-label">{format(d.value)}</text>}
          </g>
        ))}
        {refs.map((r) => {
          const rx = pad.l + slot * r.at;
          return (
            <g key={r.label}>
              <line className="ref-line" x1={rx} x2={rx} y1={pad.t - 6} y2={pad.t + ih} />
              <text x={rx + 4} y={pad.t + 4} className="ref-label">{r.label}</text>
            </g>
          );
        })}
        {xTitle && <text x={pad.l + iw / 2} y={height - 4} textAnchor="middle" className="axis-title">{xTitle}</text>}
      </svg>
      {hover != null && (
        <div className="chart-tip" style={{ left: `${(x(hover) / width) * 100}%`, top: `${(y(data[hover].value) / height) * 100}%` }}>
          <b>{format(data[hover].value)}</b>
          <span>{data[hover].label}{data[hover].hint ? ` · ${data[hover].hint}` : ""}</span>
        </div>
      )}
    </div>
  );
}

export function Meter({ label, value, max = 1, display, stacked = false }) {
  const pct = max > 0 ? Math.min(100, (value / max) * 100) : 0;
  if (stacked) {
    // Narrow cards: label and value on one line, the bar below at full width.
    return (
      <div className="meter-stacked" title={`${label}: ${display ?? value}`}>
        <div className="meter-head"><span>{label}</span><b className="num">{display ?? value}</b></div>
        <span className="meter-track" role="meter" aria-valuemin={0} aria-valuemax={max} aria-valuenow={value} aria-label={label}>
          <span className="meter-fill" style={{ width: `${pct}%`, display: "block" }} />
        </span>
      </div>
    );
  }
  return (
    <div className="meter-row" title={`${label}: ${display ?? value}`}>
      <span className="hbar-label">{label}</span>
      <span className="meter-track" role="meter" aria-valuemin={0} aria-valuemax={max} aria-valuenow={value} aria-label={label}>
        <span className="meter-fill" style={{ width: `${pct}%`, display: "block" }} />
      </span>
      <span className="num" style={{ textAlign: "right", fontWeight: 600 }}>{display ?? value}</span>
    </div>
  );
}

export function StatTile({ label, value, hint, children }) {
  return (
    <div className="stat-tile">
      <span className="label">{label}</span>
      <span className="value">{value}</span>
      {hint && <span className="hint">{hint}</span>}
      {children}
    </div>
  );
}
