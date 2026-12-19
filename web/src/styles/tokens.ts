/** Stage Line design tokens (spec section 3). tokens.css declares the same values as CSS variables. */

export const PALETTE = {
  ground: '#141826',
  surface: '#1b2033',
  'surface-2': '#232941',
  pane: '#0f1220',
  line: '#2f3654',
  text: '#eef0f8',
  muted: '#c3c7d9',
  dim: '#9aa3c2',
  coral: '#ff6b81',
  'coral-deep': '#c4324a',
  amber: '#f5b942',
  teal: '#2dd4bf',
  ice: '#9ecbff',
  lilac: '#c9b3ff',
  wine: '#3a1524',
  'hero-mid': '#1d2136',
  white: '#ffffff',
} as const;

export const TABLE_COLOURS = {
  training_rows: '#2dd4bf',
  feature_stats: '#67d4ff',
  model_versions: '#b79cff',
  batch_runs: '#f5b942',
  pipeline_events: '#d9c7a0',
  customers: '#7aa2ff',
  quarantine_rows: '#ff9f5a',
  predictions: '#ff6b81',
  customer_outcomes: '#f49ad6',
  monitor_results: '#b6e36a',
} as const;

export const FONTS = {
  display: "'Bricolage Grotesque Variable', 'Segoe UI', system-ui, sans-serif",
  body: "'Instrument Sans Variable', 'Segoe UI', system-ui, sans-serif",
  mono: "'JetBrains Mono Variable', ui-monospace, 'SFMono-Regular', Menlo, monospace",
} as const;

export const MOTION = { pulseMs: 1400, settleMs: 200, lineStaggerMs: 120, countUpMs: 600, riseMs: 550, risePx: 10, barMs: 400 } as const;

function luminance(hex: string): number {
  const channel = (i: number) => {
    const c = parseInt(hex.slice(i, i + 2), 16) / 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  };
  return 0.2126 * channel(1) + 0.7152 * channel(3) + 0.0722 * channel(5);
}

/** WCAG 2 contrast ratio of two #rrggbb colours. */
export function contrast(a: string, b: string): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}
