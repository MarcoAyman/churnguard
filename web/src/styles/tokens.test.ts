import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { FONTS, MOTION, PALETTE, TABLE_COLOURS, contrast } from './tokens';

const css = readFileSync(new URL('./tokens.css', import.meta.url), 'utf-8');
const cssVar = (name: string): string | undefined => css.match(new RegExp(`--${name}:\\s*(#[0-9a-f]{6});`))?.[1];

describe('Stage Line tokens (spec section 3)', () => {
  it('are the spec hex values', () => {
    expect(PALETTE).toEqual({
      ground: '#141826', surface: '#1b2033', 'surface-2': '#232941', pane: '#0f1220', line: '#2f3654',
      text: '#eef0f8', muted: '#c3c7d9', dim: '#9aa3c2', coral: '#ff6b81', 'coral-deep': '#c4324a',
      amber: '#f5b942', teal: '#2dd4bf', ice: '#9ecbff', lilac: '#c9b3ff', wine: '#3a1524', 'hero-mid': '#1d2136',
      white: '#ffffff',
    });
    expect(TABLE_COLOURS).toEqual({
      training_rows: '#2dd4bf', feature_stats: '#67d4ff', model_versions: '#b79cff', batch_runs: '#f5b942',
      pipeline_events: '#d9c7a0', customers: '#7aa2ff', quarantine_rows: '#ff9f5a', predictions: '#ff6b81',
      customer_outcomes: '#f49ad6', monitor_results: '#b6e36a',
    });
  });
  it('tokens.css declares the same values', () => {
    for (const [name, hex] of Object.entries(PALETTE)) expect(cssVar(name), name).toBe(hex);
    for (const [name, hex] of Object.entries(TABLE_COLOURS)) expect(cssVar(`t-${name}`), name).toBe(hex);
  });
  it('text colours pass WCAG AA on ground and surface; dim also on surface-2', () => {
    for (const fg of ['text', 'muted', 'dim', 'coral', 'amber', 'teal', 'ice', 'lilac'] as const) {
      for (const bg of ['ground', 'surface', 'pane'] as const) {
        expect(contrast(PALETTE[fg], PALETTE[bg]), `${fg} on ${bg}`).toBeGreaterThanOrEqual(4.5);
      }
    }
    expect(contrast(PALETTE.dim, PALETTE['surface-2'])).toBeGreaterThanOrEqual(4.5);
    for (const hex of Object.values(TABLE_COLOURS)) expect(contrast(hex, PALETTE.surface)).toBeGreaterThanOrEqual(4.5);
  });
  it('the primary button has dark text on coral', () => {
    expect(contrast(PALETTE.ground, PALETTE.coral)).toBeGreaterThanOrEqual(4.5);
  });
  it('motion is the five spec motions', () => {
    expect(MOTION).toEqual({ pulseMs: 1400, settleMs: 200, lineStaggerMs: 120, countUpMs: 600, riseMs: 550, risePx: 10, barMs: 400 });
  });
  it('uses the three spec font families', () => {
    expect(FONTS.display.startsWith("'Bricolage Grotesque Variable'")).toBe(true);
    expect(FONTS.body.startsWith("'Instrument Sans Variable'")).toBe(true);
    expect(FONTS.mono.startsWith("'JetBrains Mono Variable'")).toBe(true);
  });
});
