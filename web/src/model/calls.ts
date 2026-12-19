/** Who to call (spec 8.4): pure mappers from /api/risk, /api/trend and /api/eda. Shares and sums only; the
 * probabilities, losses and offers are the stage 6 and 8 numbers. */
import type { CallRow, MetricBlock, ModelBody, RiskBody, TrendBody } from '../api/types';

export type TierWord = 'HIGH' | 'MEDIUM' | 'LOW' | 'ONBOARDING';
export interface TierKpi { tier: TierWord; count: number; share: number | null; from: number | null; to: number | null }

/** One KPI per tier with its probability range: HIGH from the threshold, MEDIUM from the medium floor up to the
 * threshold, LOW below the floor; ONBOARDING is not scored (no share of scored). */
export function tierKpis(r: RiskBody): TierKpi[] {
  const share = (n: number) => (r.scored ? n / r.scored : null);
  return [
    { tier: 'HIGH', count: r.tiers.HIGH, share: share(r.tiers.HIGH), from: r.threshold, to: null },
    { tier: 'MEDIUM', count: r.tiers.MEDIUM, share: share(r.tiers.MEDIUM), from: r.medium_floor, to: r.threshold },
    { tier: 'LOW', count: r.tiers.LOW, share: share(r.tiers.LOW), from: null, to: r.medium_floor },
    { tier: 'ONBOARDING', count: r.tiers.ONBOARDING, share: null, from: null, to: null },
  ];
}

/** How the call list is made up, in rank order: the tiers it holds and how long the run of HIGH at the top is. */
export function callMix(r: RiskBody): { total: number; byTier: { tier: string; count: number }[]; leadingHigh: number } {
  const counts = new Map<string, number>();
  for (const c of r.call_list) counts.set(c.tier, (counts.get(c.tier) ?? 0) + 1);
  const sorted = [...r.call_list].sort((a, b) => a.rank - b.rank);
  const firstOther = sorted.findIndex((c) => c.tier !== 'HIGH');
  return {
    total: r.call_list_total.customers,
    byTier: [...counts.entries()].map(([tier, count]) => ({ tier, count })),
    leadingHigh: firstOther === -1 ? sorted.length : firstOther,
  };
}

/** The rows the table shows: the first `limit` by rank, or all of them. */
export const visibleCalls = (r: RiskBody, all: boolean, limit = 8): CallRow[] => {
  const sorted = [...r.call_list].sort((a, b) => a.rank - b.rank);
  return all ? sorted : sorted.slice(0, limit);
};

export interface CampaignBar { ruleId: string; action: string; customers: number; share: number; cost: number }
export interface Campaigns { bars: CampaignBar[]; customers: number; cost: number; paid: { action: string; cost: number }[]; basis: string }

/** Campaign sizes, largest first; the offers that cost money (the rest are calls the team makes anyway). */
export function campaigns(r: RiskBody): Campaigns {
  const sorted = [...r.campaigns].sort((a, b) => b.customers - a.customers || a.rule_id.localeCompare(b.rule_id));
  const max = Math.max(0, ...sorted.map((c) => c.customers));
  return {
    bars: sorted.map((c) => ({ ruleId: c.rule_id, action: c.action, customers: c.customers, share: max ? c.customers / max : 0, cost: c.total_offer_cost_eur })),
    customers: sorted.reduce((a, c) => a + c.customers, 0),
    cost: r.offer_cost_eur,
    paid: sorted.filter((c) => c.total_offer_cost_eur > 0).map((c) => ({ action: c.action, cost: c.total_offer_cost_eur })),
    basis: sorted[0]?.cost_basis ?? '',
  };
}

export interface TrendFacts {
  points: { x: number; y: number }[]; labels: string[]; switches: { x: number; version: string }[];
  versions: { version: string; from: string; to: string }[];
  min: number; max: number; peak: { share: number; date: string }; last: { share: number; date: string };
  driftRuns: number; domain: [number, number]; ticks: number[]; years: string;
}

/** The share-HIGH line over the last scoring runs: points, the runs where the version label changes, and a y domain in
 * whole 2-point steps. */
export function trendFacts(t: TrendBody): TrendFacts | null {
  const runs = t.runs;
  if (!runs.length) return null;
  const shares = runs.map((r) => r.share_high);
  const min = Math.min(...shares);
  const max = Math.max(...shares);
  const switches: TrendFacts['switches'] = [];
  const versions: TrendFacts['versions'] = [];
  runs.forEach((r, i) => {
    const v = r.model_version ?? null;
    if (v === null) return;
    const open = versions[versions.length - 1];
    if (open && open.version === v) open.to = r.as_of_date;
    else versions.push({ version: v, from: r.as_of_date, to: r.as_of_date });
    if (i > 0 && runs[i - 1].model_version && runs[i - 1].model_version !== v) switches.push({ x: i, version: v });
  });
  const peakIndex = shares.indexOf(max);
  const step = 0.02;
  const lo = Math.floor(min / step) * step;
  const hi = Math.max(lo + step, Math.ceil(max / step) * step);
  const ticks: number[] = [];
  for (let v = lo; v <= hi + 1e-9; v += step) ticks.push(Math.round(v * 1000) / 1000);
  const years = [...new Set(runs.map((r) => r.as_of_date.slice(0, 4)))];
  return {
    points: shares.map((y, x) => ({ x, y })), labels: runs.map((r) => r.as_of_date.slice(5, 10)), switches, versions,
    min, max, peak: { share: max, date: runs[peakIndex].as_of_date }, last: { share: shares[shares.length - 1], date: runs[runs.length - 1].as_of_date },
    driftRuns: runs.filter((r) => r.drift_alert).length, domain: [Math.round(lo * 1000) / 1000, Math.round(hi * 1000) / 1000], ticks,
    years: years.length > 1 ? `${years[0]} to ${years[years.length - 1]}` : years[0],
  };
}

/** Every other x label (always the last), so the dates never collide in a narrow card. */
export const sparseLabels = (labels: string[]): { x: number; label: string }[] =>
  labels.flatMap((label, x) => ((labels.length - 1 - x) % 2 === 0 ? [{ x, label }] : []));

// ---------------------------------------------------------------- CSV, built in the browser (works in snapshot mode)

const CSV_COLUMNS = [
  'rank', 'customer_id', 'probability', 'tier', 'reason_1', 'reason_2', 'reason_3', 'rule_id', 'action', 'channel', 'owner', 'expected_loss_eur', 'cost_eur',
] as const;

const cell = (v: string | number): string => {
  // A text cell that starts like a formula is prefixed with ' so a spreadsheet shows it instead of running it.
  const s = typeof v === 'string' && /^[=+\-@\t\r]/.test(v) ? `'${v}` : String(v);
  return /[",\n\r]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
};

/** The call list as CSV, one row per customer in rank order, the three reasons in their own columns. */
export function callCsv(r: RiskBody): string {
  const rows = [...r.call_list].sort((a, b) => a.rank - b.rank).map((c) => [
    c.rank, c.customer_id, c.probability, c.tier, c.reasons[0] ?? '', c.reasons[1] ?? '', c.reasons[2] ?? '', c.rule_id, c.action, c.channel, c.owner,
    c.expected_loss_eur, c.cost_eur,
  ]);
  return [CSV_COLUMNS.join(','), ...rows.map((row) => row.map(cell).join(','))].join('\r\n') + '\r\n';
}

export const csvName = (r: RiskBody): string => `churnguard_call_list_${r.as_of_date}.csv`;

export interface FlagFacts { right: number; flagged: number; share: number; scoreableRight: number | null; scoreableFlagged: number | null }

/** How many flags were real churners on the held-out test set of the model that made this call list (only when the
 * production model scored it), overall and on the scoreable customers the list is drawn from. */
export function flagFacts(risk: RiskBody, model: ModelBody | null): FlagFacts | null {
  const p = model?.production;
  if (!p || p.version !== risk.model_version) return null;
  const hits = (m: MetricBlock | undefined) =>
    m?.flagged === undefined ? null : { right: m.true_positives ?? Math.round((m.precision ?? 0) * m.flagged), flagged: m.flagged };
  const all = hits(p.metrics.test);
  if (!all || !all.flagged) return null;
  const sc = hits(p.metrics.test_scoreable);
  return { right: all.right, flagged: all.flagged, share: all.right / all.flagged, scoreableRight: sc?.right ?? null, scoreableFlagged: sc?.flagged ?? null };
}
