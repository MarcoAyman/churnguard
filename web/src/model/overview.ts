// web/src/model/overview.ts
import type { LatestScoring, MetricBlock, ResultsBody, StageCard } from '../api/types';
import { fmtDec, fmtInt } from './format';

export interface TierRow { tier: 'HIGH' | 'MEDIUM' | 'LOW'; count: number; share: number }
export const tierRows = (s: LatestScoring): TierRow[] =>
  (['HIGH', 'MEDIUM', 'LOW'] as const).map((tier) => ({ tier, count: s.tiers[tier], share: s.scored ? s.tiers[tier] / s.scored : 0 }));

export const leakSplit = (d: NonNullable<ResultsBody['dataset']>) => ({
  kept: d.customers, removed: d.copies_removed, keptShare: d.customers / d.raw_rows, removedShare: d.copies_removed / d.raw_rows,
});

/** Recall and precision as counts: "25 of 36 churners", "25 of 50 flags". */
export const caught = (m: MetricBlock) => ({
  caught: Math.round((m.recall ?? 0) * (m.n_churned ?? 0)), churners: m.n_churned,
  right: Math.round((m.precision ?? 0) * (m.flagged ?? 0)), flagged: m.flagged,
});

const FRACTIONS: [number, string][] = [[1 / 2, 'One in two'], [2 / 3, 'Two in three'], [3 / 4, 'Three in four'], [4 / 5, 'Four in five'], [9 / 10, 'Nine in ten']];
export const roughFraction = (share: number): string =>
  FRACTIONS.reduce((best, f) => (Math.abs(f[0] - share) < Math.abs(best[0] - share) ? f : best))[1];

const n = (v: unknown) => (typeof v === 'number' ? v : null);

/** One line per stage card from that stage's manifest metrics (stage 6 to 8 use the latest scoring run). */
export function stageFact(card: StageCard, scoring: LatestScoring | null): string {
  const m = card.metrics;
  switch (card.number) {
    case 0: return `${fmtInt(n(m.rows))} rows x ${fmtInt(n(m.columns))} columns`;
    case 1: return `${fmtInt(n(m.copies_removed))} copies removed`;
    case 2: return card.tested_columns == null ? `${fmtInt(n(m.rows))} training rows tested` : `${fmtInt(card.tested_columns)} columns tested`;
    case 3: return `${fmtInt(n(m.inputs))} model inputs`;
    case 4: return `threshold ${fmtDec(n(m.threshold), 4)}`;
    case 5: return `${card.model_version ?? ''} in ${String(m.registered_stage ?? 'the registry')}`.trim();
    case 6: return `${fmtInt(scoring?.scored ?? n(m.scored))} scored, ${fmtInt(scoring?.rows_quarantined ?? n(m.rows_quarantined))} rows refused`;
    case 7: {
      const alerts = n(m.alerts) ?? 0;
      return alerts === 0 ? 'no alerts' : `${alerts} ${card.level === 'critical' ? 'critical ' : ''}alert${alerts === 1 ? '' : 's'}`;
    }
    case 8: return `${fmtInt(n(m.call_list))} customers to call`;
    default: return '';
  }
}
