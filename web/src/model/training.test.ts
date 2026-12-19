// web/src/model/training.test.ts
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import type { EdaBody, ModelBody, TrainingBody } from '../api/types';
import {
  categoricalTests, cleaningSteps, costFacts, curveFacts, dropSummary, effectScale, engineeredRows, families, fitFacts, fmtParam,
  gateCards, goldenFacts, leakFacts, metricSets, numericTests, params, registryFacts, shapBars, shortRun, splitRows, targetEncoded, tenureRows,
  testBounds, timesAverage,
} from './training';

const load = <T>(name: string): T => JSON.parse(readFileSync(new URL(`../../public/data/${name}`, import.meta.url), 'utf-8')) as T;
const t = load<TrainingBody>('training.json');
const eda = load<EdaBody>('eda.json');
const model = load<ModelBody>('model.json');

describe('training story mappers on the committed snapshot', () => {
  it('prints a run by its short id', () => {
    expect(shortRun('20261218-165111_training_3887f1b9')).toBe('3887f1b9');
  });

  it('the leak facts add up: kept + removed = rows read, family sizes cover every family', () => {
    const f = leakFacts(t);
    expect(f.customersKept + f.copiesRemoved).toBe(f.rowsRead);
    expect(f.keptShare).toBeCloseTo(f.customersKept / f.rowsRead, 12);
    expect(f.sizes.reduce((a, s) => a + s.count, 0)).toBe(f.families);
    expect(f.sizes.reduce((a, s) => a + s.size * s.count, 0)).toBe(f.rowsRead - Number(t.cleaning.metrics.rejected ?? 0));
    expect(f.sizes.map((s) => s.size)).toEqual([...f.sizes.map((s) => s.size)].sort((a, b) => a - b));
  });

  it('folds the clip steps into one row and keeps every other step in order', () => {
    const { rows, clipColumns } = cleaningSteps(t);
    const clips = t.cleaning.steps.filter((s) => s.step === 'clip');
    expect(clipColumns).toBe(clips.length);
    expect(rows.filter((r) => r.step === 'clip')).toHaveLength(1);
    expect(rows).toHaveLength(t.cleaning.steps.length - clips.length + 1);
    expect(rows.reduce((a, r) => a + r.rows, 0)).toBe(t.cleaning.steps.reduce((a, s) => a + Number(s.rows_affected), 0));
    const key = rows.filter((r) => r.key);
    expect(key.map((r) => r.step)).toEqual(['dedupe_families']);
    expect(key[0].rows).toBe(t.cleaning.metrics.copies_removed);
  });

  it('the split rows add up to the customers kept', () => {
    const rows = splitRows(t);
    expect(rows.map((r) => r.split)).toEqual(['train', 'val', 'test']);
    expect(rows.reduce((a, r) => a + r.rows, 0)).toBe(t.cleaning.metrics.rows_out);
    const val = rows.find((r) => r.split === 'val')!;
    expect(val.scoreable).toBe(t.registry.sets.val_scoreable!.n_samples);
  });

  it('orders numeric tests by effect size and marks the drop candidates', () => {
    const rows = numericTests(t);
    expect(rows).toHaveLength(t.eda.numeric.length);
    for (let i = 1; i < rows.length; i += 1) expect(Math.abs(rows[i - 1].d)).toBeGreaterThanOrEqual(Math.abs(rows[i].d));
    const drops = new Set(t.eda.drop_candidates.filter((r) => r.kind === 'numeric').map((r) => r.feature));
    expect(new Set(rows.filter((r) => r.dropCandidate).map((r) => r.feature))).toEqual(drops);
    expect(rows[0].feature).toBe('tenure_months');
  });

  it('orders categorical tests by Cramer\'s V, joins the stage 3 decision and applies the configured rule', () => {
    const rows = categoricalTests(t, eda.cramers_v_rule);
    expect(rows).toHaveLength(t.eda.categorical.length);
    for (let i = 1; i < rows.length; i += 1) expect(rows[i - 1].v).toBeGreaterThanOrEqual(rows[i].v);
    for (const r of rows) {
      expect(r.decision).not.toBe('');
      expect(r.passesRule).toBe(r.v >= eda.cramers_v_rule);
      if (r.passesRule) expect(r.decision).toBe('target_encode');
    }
    expect(rows.filter((r) => r.passesRule).map((r) => r.feature).sort()).toEqual(targetEncoded(t).sort());
  });

  it('gives an effect bar headroom over the largest value and the rule', () => {
    expect(effectScale([-1, 0.5])).toBeCloseTo(1.25);
    expect(effectScale([0.1], 0.2)).toBeCloseTo(0.25);
    expect(effectScale([])).toBe(1);
  });

  it('sums up the drop candidates and the VIF check', () => {
    const d = dropSummary(t);
    expect(d.count).toBe(t.eda.metrics.drop_candidates);
    expect(d.numeric.length + d.categorical.length).toBe(d.count);
    expect(d.maxVif).toBe(t.eda.metrics.max_vif);
    expect(d.vifColumns).toBe(t.eda.vif.length);
    expect(d.maxVifFeature).toBe('order_count');
  });

  it('tenure segments plus the unknown-tenure row add up to the training split', () => {
    expect(eda.tenure_unknown).toBeDefined();
    const { rows, total, churned } = tenureRows(eda);
    const train = splitRows(t).find((r) => r.split === 'train')!;
    expect(total).toBe(train.rows);
    expect(churned).toBe(train.churned);
    expect(rows[rows.length - 1].label).toBeNull();
    rows.forEach((r) => expect(r.rate).toBeCloseTo(r.churned / r.n, 12));
  });

  it('puts the tenure-0 churn rate against the training average', () => {
    expect(timesAverage(eda.tenure0.rate, eda.churn_rate)).toBeCloseTo(eda.tenure0.rate! / eda.churn_rate!, 12);
    expect(timesAverage(null, 0.2)).toBeNull();
    expect(timesAverage(0.5, 0)).toBeNull();
  });

  it('joins the 17 engineered features with their tests and flags constant and not-significant ones', () => {
    const rows = engineeredRows(t);
    expect(rows).toHaveLength(t.features.groups.engineered);
    expect(rows.every((r) => r.d !== null && r.formula !== '' && r.reason !== '')).toBe(true);
    expect(rows.filter((r) => r.constant).map((r) => r.feature)).toEqual(['order_value_declining_flag']);
    expect(rows.filter((r) => r.notSignificant).map((r) => r.feature)).toEqual(['recency_risk_score']);
    expect(families(rows)).toHaveLength(5);
  });

  it('the input groups add up to the model inputs', () => {
    const g = t.features.groups;
    expect(g.raw + g.engineered + g.one_hot).toBe(g.inputs);
    expect(targetEncoded(t)).toHaveLength(g.target_encoded);
  });

  it('lists the parameters and formats them as the run folder means them', () => {
    expect(params(t).map((p) => p.name)).toContain('max_depth');
    expect(fmtParam(7)).toBe('7');
    expect(fmtParam(0.029371577172626635)).toBe('0.0294');
    expect(fmtParam(5.198795180722891)).toBe('5.199');
    expect(fmtParam('logloss')).toBe('logloss');
  });

  it('reads the chosen point off the threshold curve', () => {
    const c = curveFacts(t)!;
    expect(c.points).toBe(t.model.curve.length);
    expect(c.threshold).toBe(t.model.thresholds!.decision_threshold);
    expect(c.floor).toBe(t.model.thresholds!.medium_floor);
    expect(c.recall).toBeCloseTo(t.model.thresholds!.recall_at_threshold, 9);
    expect(c.recall).toBeCloseTo(t.registry.sets.val!.recall, 9);
    expect(c.precision).toBeCloseTo(t.registry.sets.val!.precision, 9);
    for (let i = 1; i < c.recallLine.length; i += 1) expect(c.recallLine[i].x).toBeGreaterThanOrEqual(c.recallLine[i - 1].x);
  });

  it('labels the SHAP bars that are engineered features', () => {
    const bars = shapBars(t, model);
    expect(bars).toHaveLength(10);
    expect(bars[0]).toMatchObject({ feature: 'tenure_months', share: 1, engineered: false });
    expect(bars.filter((b) => b.engineered).map((b) => b.feature)).toEqual(
      t.model.shap!.top.map((r) => r.feature).filter((f) => t.features.dictionary.some((d) => d.feature === f)),
    );
  });

  it('fit facts are the stage 4 metrics', () => {
    const f = fitFacts(t);
    expect(f.trainAuc).toBe(t.model.metrics.train_auc);
    expect(f.valAuc).toBe(t.model.metrics.val_auc);
    expect(f.gap).toBeCloseTo(f.trainAuc! - f.valAuc!, 12);
    expect(f.seconds).toBe(t.model.duration_ms! / 1000);
  });

  it('keeps the four metric sets in order with consistent confusion counts', () => {
    const sets = metricSets(t);
    expect(sets.map((s) => s.key)).toEqual(['val', 'val_scoreable', 'test', 'test_scoreable']);
    for (const { m } of sets) {
      expect(m.true_positives + m.false_positives + m.false_negatives + m.true_negatives).toBe(m.n_samples);
      expect(m.true_positives + m.false_negatives).toBe(m.n_churned);
    }
    expect(gateCards(t).every((g) => g.passed === g.value >= g.limit)).toBe(true);
  });

  it('measures the test-set shortfall against the validation gates, with the counts behind it', () => {
    const b = testBounds(t);
    const test = t.registry.sets.test!;
    expect(b.map((x) => x.metric)).toEqual(['recall', 'precision']);
    expect(b[0]).toMatchObject({ value: test.recall, met: test.recall >= b[0].bound, hits: test.true_positives, of: test.n_churned });
    expect(b[1]).toMatchObject({ value: test.precision, of: test.true_positives + test.false_positives });
    b.forEach((x) => expect(x.shortfall).toBeCloseTo(x.met ? 0 : x.bound - x.value, 12));
  });

  it('prices the test set with the registered cost weights against flagging nobody', () => {
    const all = costFacts(t, model, 'all')!;
    expect(all.model).toBe(t.registry.sets.test!.cost_eur);
    expect(all.fn).toBe(model.production!.cost_fn_eur);
    expect(all.fp).toBe(model.production!.cost_fp_eur);
    expect(all.nobody).toBe(all.fn * t.registry.sets.test!.n_churned);
    expect(all.reduction).toBeCloseTo(1 - all.model / all.nobody, 4);
    const scoreable = costFacts(t, model, 'scoreable')!;
    expect(scoreable.model).toBe(t.registry.sets.test_scoreable!.cost_eur);
    expect(costFacts(t, null, 'all')!.model).toBe(all.model);
  });

  it('shows where the model is now, not the stage it was registered in', () => {
    const r = registryFacts(t, model);
    expect(r.version).toBe(t.model_version);
    expect(r.stageNow).toBe('production');
    expect(r.stageNow).toBe(t.registry.stage_now ?? r.stageNow);
    expect(r.promotedAt).toBe(model.production!.promoted_at);
  });

  it('golden check: the production run came before the pin, so the Run project that reproduced it speaks', () => {
    expect(t.registry.golden.status).toBe('no_golden');
    const rep = t.registry.golden_reproduced!;
    const g = goldenFacts(t, rep.run_id);
    expect(g).toMatchObject({ kind: 'reproduced', status: rep.status, compared: rep.compared, passed: rep.passed, failed: rep.failed, runId: rep.run_id, byProject: true });
    expect(g.tone).toBe(rep.status === 'match' && rep.failed === 0 ? 'teal' : 'coral');
    expect(goldenFacts(t, null).byProject).toBe(false);
  });

  it('golden check: falls back to the run\'s own check when nothing reproduced it, and keeps an own match', () => {
    const none = { ...t, registry: { ...t.registry, golden_reproduced: null } };
    expect(goldenFacts(none, null)).toMatchObject({ kind: 'own', status: 'no_golden', tone: 'dim', runId: null });
    const own = { ...t, registry: { ...t.registry, golden: { status: 'match', golden: 'g.json', compared: 33 } } };
    expect(goldenFacts(own, null)).toMatchObject({ kind: 'own', status: 'match', compared: 33, tone: 'teal' });
    const bad = { ...t, registry: { ...t.registry, golden_reproduced: { run_id: 'r', status: 'mismatch', compared: 33, passed: 31, failed: 2 } } };
    expect(goldenFacts(bad, null)).toMatchObject({ kind: 'reproduced', tone: 'coral', failed: 2 });
  });
});
