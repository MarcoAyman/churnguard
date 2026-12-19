import { useRef } from 'react';
import { useWidth } from '../app/useWidth';
import { linePath, scale, type Point } from '../model/charts';
import css from './LineChart.module.css';

export interface Series { label: string; tone: 'ice' | 'teal' | 'amber' | 'coral'; points: Point[]; endLabel?: string }
export interface Band { y: number; label: string; tone: 'amber' | 'coral' }
export interface Marker { x: number; label: string }

/** A hand-written SVG line chart drawn at real pixel width. Direct labels on the series ends, dashed bands and
 * markers; `summary` is the text alternative read by screen readers. */
export function LineChart({ series, xDomain, yDomain, xTicks, yTicks, bands = [], markers = [], height = 260, testId, summary }: {
  series: Series[]; xDomain: [number, number]; yDomain: [number, number]; xTicks: { x: number; label: string }[];
  yTicks: { y: number; label: string }[]; bands?: Band[]; markers?: Marker[]; height?: number; testId: string; summary: string;
}) {
  const box = useRef<HTMLDivElement>(null);
  const width = useWidth(box);
  const pad = { l: 44, r: 92, t: 12, b: 28 };
  const sx = scale(xDomain, [pad.l, width - pad.r]);
  const sy = scale(yDomain, [height - pad.b, pad.t]);
  return (
    <div ref={box} className={css.box} data-testid={testId}>
      <svg width={width} height={height} role="img" aria-label={summary}>
        {yTicks.map((t) => (
          <g key={`y${t.y}`}>
            <line x1={pad.l} x2={width - pad.r} y1={sy(t.y)} y2={sy(t.y)} className={css.grid} />
            <text x={pad.l - 8} y={sy(t.y) + 4} className={css.tick} textAnchor="end">{t.label}</text>
          </g>
        ))}
        {xTicks.map((t) => <text key={`x${t.x}`} x={sx(t.x)} y={height - 8} className={css.tick} textAnchor="middle">{t.label}</text>)}
        {bands.map((b) => (
          <g key={b.label}>
            <line x1={pad.l} x2={width - pad.r} y1={sy(b.y)} y2={sy(b.y)} className={`${css.band} ${css[b.tone]}`} />
            <text x={width - pad.r + 6} y={sy(b.y) + 4} className={`${css.bandLabel} ${css[b.tone]}`}>{b.label}</text>
          </g>
        ))}
        {markers.map((m) => (
          <g key={m.label}>
            <line x1={sx(m.x)} x2={sx(m.x)} y1={pad.t} y2={height - pad.b} className={css.marker} />
            <text x={sx(m.x) + 4} y={pad.t + 10} className={css.markerLabel}>{m.label}</text>
          </g>
        ))}
        {series.map((s) => {
          const last = s.points[s.points.length - 1];
          return (
            <g key={s.label} className={css[s.tone]}>
              <path d={linePath(s.points, sx, sy)} className={css.line} />
              {s.points.map((p) => <circle key={`${p.x}`} cx={sx(p.x)} cy={sy(p.y)} r={3} className={css.point} />)}
              {last && <text x={sx(last.x) + 8} y={sy(last.y) + 4} className={css.end}>{s.endLabel ?? s.label}</text>}
            </g>
          );
        })}
      </svg>
    </div>
  );
}
