// web/src/model/overview.test.ts
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import type { OverviewBody } from '../api/types';
import { caught, leakSplit, roughFraction, stageFact, tierRows } from './overview';

const body = JSON.parse(readFileSync(new URL('../../public/data/overview.json', import.meta.url), 'utf-8')) as OverviewBody;

describe('overview mappers on the committed snapshot', () => {
  it('tier rows add up to the customers scored', () => {
    const s = body.latest_scoring!;
    const rows = tierRows(s);
    expect(rows.map((r) => r.tier)).toEqual(['HIGH', 'MEDIUM', 'LOW']);
    expect(rows.reduce((a, r) => a + r.count, 0)).toBe(s.scored);
    rows.forEach((r) => expect(r.share).toBeCloseTo(r.count / s.scored, 12));
  });
  it('the leak split is the stage 1 numbers', () => {
    const d = body.results!.dataset!;
    const split = leakSplit(d);
    expect(split.kept + split.removed).toBe(d.raw_rows);
    expect(split).toMatchObject({ kept: d.customers, removed: d.copies_removed });
  });
  it('counts behind recall and precision come from the metric block', () => {
    const t = body.results!.model.test!;
    expect(caught(t)).toEqual({ caught: Math.round(t.recall! * t.n_churned!), churners: t.n_churned, right: Math.round(t.precision! * t.flagged!), flagged: t.flagged });
  });
  it('every stage card has a fact from its manifest metrics', () => {
    for (const card of body.stages) expect(stageFact(card, body.latest_scoring), card.name).not.toBe('');
  });
});

describe('roughFraction', () => {
  it('names the nearest simple fraction', () => {
    expect(roughFraction(0.739)).toBe('Three in four');
    expect(roughFraction(0.5)).toBe('One in two');
    expect(roughFraction(0.66)).toBe('Two in three');
    expect(roughFraction(0.81)).toBe('Four in five');
    expect(roughFraction(0.9)).toBe('Nine in ten');
  });
});
