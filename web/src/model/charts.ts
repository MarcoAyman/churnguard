export interface Point { x: number; y: number }

export function scale([d0, d1]: [number, number], [r0, r1]: [number, number]): (v: number) => number {
  const k = d1 === d0 ? 0 : (r1 - r0) / (d1 - d0);
  return (v) => Math.round((r0 + (v - d0) * k) * 100) / 100;
}

export function linePath(points: Point[], sx: (v: number) => number, sy: (v: number) => number): string {
  return points.map((p, i) => `${i ? 'L' : 'M'}${sx(p.x)} ${sy(p.y)}`).join(' ');
}

export function ticks(min: number, max: number, count: number): number[] {
  const step = (max - min) / count;
  return Array.from({ length: count + 1 }, (_, i) => Math.round((min + i * step) * 1e6) / 1e6);
}

/** Share of the track a bar fills (0.6 % minimum so a zero still shows where the bar starts). */
export const barShare = (value: number, max: number): number => Math.min(1, Math.max(0.006, max > 0 ? value / max : 0));
