import { describe, expect, it } from 'vitest';
import { barShare, linePath, scale, ticks } from './charts';

describe('chart math', () => {
  it('maps a domain onto a range', () => {
    const s = scale([0, 0.5], [200, 0]);
    expect(s(0)).toBe(200);
    expect(s(0.25)).toBe(100);
    expect(s(0.5)).toBe(0);
  });
  it('draws a polyline path', () => {
    expect(linePath([{ x: 0, y: 0 }, { x: 1, y: 0.5 }], scale([0, 1], [0, 100]), scale([0, 0.5], [50, 0]))).toBe('M0 50 L100 0');
  });
  it('makes evenly spaced ticks', () => {
    expect(ticks(0, 0.4, 4)).toEqual([0, 0.1, 0.2, 0.3, 0.4]);
  });
  it('clamps a bar share and keeps a sliver for tiny values', () => {
    expect(barShare(0.448, 0.5)).toBeCloseTo(0.896);
    expect(barShare(0, 0.5)).toBe(0.006);
    expect(barShare(2, 0.5)).toBe(1);
  });
});
