// web/src/model/calls.test.ts
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import type { ModelBody, RiskBody, TrendBody } from '../api/types';
import { callCsv, callMix, campaigns, csvName, flagFacts, sparseLabels, tierKpis, trendFacts, visibleCalls } from './calls';

const load = <T>(name: string): T => JSON.parse(readFileSync(new URL(`../../public/data/${name}`, import.meta.url), 'utf-8')) as T;
const risk = load<RiskBody>('risk.json');
const trend = load<TrendBody>('trend.json');
const model = load<ModelBody>('model.json');

/** A small CSV reader for the test: quoted cells may hold commas, quotes and line breaks. */
function parseCsv(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let cell = '';
  let quoted = false;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') { cell += '"'; i += 1; } else if (ch === '"') quoted = false; else cell += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ',') { row.push(cell); cell = ''; } else if (ch === '\r') continue;
    else if (ch === '\n') { row.push(cell); rows.push(row); row = []; cell = ''; } else cell += ch;
  }
  return rows;
}

describe('who-to-call mappers on the committed snapshot', () => {
  it('tier KPIs carry the counts, the probability ranges and the share of scored', () => {
    const k = tierKpis(risk);
    expect(k.map((x) => x.tier)).toEqual(['HIGH', 'MEDIUM', 'LOW', 'ONBOARDING']);
    expect(k[0]).toMatchObject({ count: risk.tiers.HIGH, from: risk.threshold, to: null });
    expect(k[1]).toMatchObject({ count: risk.tiers.MEDIUM, from: risk.medium_floor, to: risk.threshold });
    expect(k[2]).toMatchObject({ count: risk.tiers.LOW, from: null, to: risk.medium_floor });
    expect(k[3]).toMatchObject({ count: risk.tiers.ONBOARDING, share: null });
    expect(k.slice(0, 3).reduce((a, x) => a + x.count, 0)).toBe(risk.scored);
    expect(k[0].share).toBeCloseTo(risk.tiers.HIGH / risk.scored, 12);
  });

  it('the call list is the HIGH and MEDIUM customers, HIGH first', () => {
    const mix = callMix(risk);
    expect(mix.total).toBe(risk.call_list.length);
    expect(mix.byTier).toEqual([{ tier: 'HIGH', count: risk.tiers.HIGH }, { tier: 'MEDIUM', count: risk.tiers.MEDIUM }]);
    expect(mix.leadingHigh).toBe(risk.tiers.HIGH);
    const loss = risk.call_list.reduce((a, c) => a + c.expected_loss_eur, 0);
    expect(loss).toBeCloseTo(risk.call_list_total.expected_loss_eur, 1);
  });

  it('shows 8 rows by rank, or all of them', () => {
    const eight = visibleCalls(risk, false);
    expect(eight.map((c) => c.rank)).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
    expect(visibleCalls(risk, true)).toHaveLength(risk.call_list.length);
    expect(eight.every((c) => c.reasons.length === 3)).toBe(true);
  });

  it('campaign sizes cover the whole call list and the offer cost is the paid offers', () => {
    const c = campaigns(risk);
    expect(c.customers).toBe(risk.call_list_total.customers);
    expect(c.bars[0].share).toBe(1);
    for (let i = 1; i < c.bars.length; i += 1) expect(c.bars[i - 1].customers).toBeGreaterThanOrEqual(c.bars[i].customers);
    expect(c.paid.reduce((a, p) => a + p.cost, 0)).toBeCloseTo(risk.offer_cost_eur, 6);
    expect(c.cost).toBe(risk.offer_cost_eur);
    expect(c.basis).toContain('assumption');
  });

  it('the share-HIGH trend marks the runs where the version label changes', () => {
    const f = trendFacts(trend)!;
    expect(f.points).toHaveLength(trend.runs.length);
    expect(f.switches.map((s) => s.version)).toEqual(['v3.0.1', 'v3.0.2']);
    expect(f.switches.map((s) => trend.runs[s.x].model_version)).toEqual(['v3.0.1', 'v3.0.2']);
    expect(f.versions.map((v) => v.version)).toEqual(['v3.0.0', 'v3.0.1', 'v3.0.2']);
    expect(f.versions[0].from).toBe(trend.runs[0].as_of_date);
    expect(f.last.share).toBe(trend.runs[trend.runs.length - 1].share_high);
    expect(f.domain[0]).toBeLessThanOrEqual(f.min);
    expect(f.domain[1]).toBeGreaterThanOrEqual(f.max);
    expect(f.ticks[0]).toBe(f.domain[0]);
    expect(f.ticks[f.ticks.length - 1]).toBe(f.domain[1]);
    expect(f.driftRuns).toBe(trend.runs.filter((r) => r.drift_alert).length);
    expect(trendFacts({ runs: [] })).toBeNull();
  });

  it('labels every other run and always the newest', () => {
    expect(sparseLabels(['a', 'b', 'c', 'd'])).toEqual([{ x: 1, label: 'b' }, { x: 3, label: 'd' }]);
    expect(sparseLabels(['a', 'b', 'c'])).toEqual([{ x: 0, label: 'a' }, { x: 2, label: 'c' }]);
  });

  it('the CSV holds every customer on the call list, reasons in their own columns', () => {
    const rows = parseCsv(callCsv(risk));
    expect(rows[0]).toEqual(['rank', 'customer_id', 'probability', 'tier', 'reason_1', 'reason_2', 'reason_3', 'rule_id', 'action', 'channel', 'owner', 'expected_loss_eur', 'cost_eur']);
    expect(rows).toHaveLength(risk.call_list.length + 1);
    const first = risk.call_list.find((c) => c.rank === 1)!;
    expect(rows[1]).toEqual([
      '1', first.customer_id, String(first.probability), first.tier, ...first.reasons, first.rule_id, first.action, first.channel, first.owner,
      String(first.expected_loss_eur), String(first.cost_eur),
    ]);
    expect(csvName(risk)).toBe(`churnguard_call_list_${risk.as_of_date}.csv`);
  });

  it('quotes cells that hold commas, quotes or line breaks', () => {
    const tricky = { ...risk, call_list: [{ ...risk.call_list[0], reasons: ['a, b', 'say "hi"', 'x\ny'] }] };
    const rows = parseCsv(callCsv(tricky));
    expect(rows[1].slice(4, 7)).toEqual(['a, b', 'say "hi"', 'x\ny']);
  });

  it('prefixes text cells that start like a spreadsheet formula, never numbers', () => {
    const tricky = { ...risk, call_list: [{ ...risk.call_list[0], reasons: ['=1+1', '@SUM(A1)', '-2+3'] }] };
    const rows = parseCsv(callCsv(tricky));
    expect(rows[1].slice(4, 7)).toEqual(["'=1+1", "'@SUM(A1)", "'-2+3"]);
    expect(rows[1][2]).toBe(String(risk.call_list[0].probability));
  });
});

describe('flags that were real churners', () => {
  it('reads the test confusion counts of the model that made the list', () => {
    const f = flagFacts(risk, model)!;
    const t = model.production!.metrics.test!;
    const s = model.production!.metrics.test_scoreable!;
    expect(f).toEqual({ right: t.true_positives, flagged: t.flagged, share: t.true_positives! / t.flagged!, scoreableRight: s.true_positives, scoreableFlagged: s.flagged });
  });
  it('says nothing when another model scored the list or no model is in production', () => {
    expect(flagFacts({ ...risk, model_version: 'v0.0.1' }, model)).toBeNull();
    expect(flagFacts(risk, null)).toBeNull();
  });
});
