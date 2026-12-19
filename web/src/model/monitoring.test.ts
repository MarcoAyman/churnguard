import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import type { Alert, CohortsBody, ModelBody, MonitoringBody, TrendBody } from '../api/types';
import {
  alertHeadline, cohortMax, cohortReferences, cohortRows, heartbeat, inputCounts, latestCohort, plainValue, predictionDrift,
  productionReference, psiHistory, psiMax, psiTone, quarantineShare, quietInputs, refusedRows, rowsRange, runShort, schemaRows,
  sameFileVersions, statusWord, steadyApplies, topAlert, warnedCohorts,
} from './monitoring';

const read = <T>(rel: string): T => JSON.parse(readFileSync(new URL(`../../public/data/${rel}`, import.meta.url), 'utf-8')) as T;
const m = read<MonitoringBody>('monitoring.json');
const cohorts = read<CohortsBody>('cohorts.json');
const trend = read<TrendBody>('trend.json');
const model = read<ModelBody>('model.json');

describe('status words', () => {
  it('prints monitor statuses and run levels as chip words', () => {
    expect(['none', 'ok', 'warning', 'warn', 'critical', 'error', null, 'failed'].map(statusWord))
      .toEqual(['OK', 'OK', 'WARN', 'WARN', 'CRITICAL', 'ERROR', 'NONE', 'FAILED']);
    expect([psiTone('critical'), psiTone('warning'), psiTone('none')]).toEqual(['coral', 'amber', 'ice']);
  });
});

describe('data drift on the committed snapshot', () => {
  it('counts inputs per PSI status', () => {
    const c = inputCounts(m.drift);
    expect(c.total).toBe(m.drift.length);
    expect(c.critical).toBe(m.drift.filter((d) => d.status === 'critical').length);
    expect(c.warning).toBe(m.drift.filter((d) => d.status === 'warning').length);
    expect(c.critical + c.warning).toBeLessThanOrEqual(c.total);
  });
  it('scales the PSI axis to 0.5 or the next tenth above the largest value', () => {
    expect(psiMax([0.04, 0.3])).toBe(0.5);
    expect(psiMax([0.661])).toBe(0.7);
    expect(psiMax([0.6])).toBe(0.6);
    expect(psiMax([])).toBe(0.5);
    expect(psiMax(m.drift.map((d) => d.psi))).toBeGreaterThanOrEqual(Math.max(...m.drift.map((d) => d.psi)));
  });
  it('names the row range and the highest quiet PSI', () => {
    const r = rowsRange(m.drift)!;
    expect(r.min).toBe(Math.min(...m.drift.map((d) => d.n_rows)));
    expect(r.max).toBe(Math.max(...m.drift.map((d) => d.n_rows)));
    expect(rowsRange([])).toBeNull();
    const q = quietInputs(m.drift);
    const quiet = m.drift.filter((d) => d.status === 'none');
    expect(q).toEqual({ count: quiet.length, max: Math.max(...quiet.map((d) => d.psi)) });
  });
});

describe('alert banner', () => {
  it('leads with the first critical alert, read as a drifted input', () => {
    const a = topAlert(m.alerts)!;
    expect(a.level).toBe('critical');
    const h = alertHeadline(a, m.drift, m.bands);
    const row = m.drift.find((d) => d.feature === a.subject)!;
    expect(h).toEqual({ kind: 'drift', feature: row.feature, psi: row.psi, band: 'critical', bandValue: m.bands.psi.critical });
  });
  it('prints any other alert without its rule prefix', () => {
    const other: Alert = { rule: 'A3', level: 'warn', subject: 'file', value: 0.05, threshold: 'x', message: 'A3 warn: quarantine rate 5.0%' };
    expect(alertHeadline(other, m.drift, m.bands)).toEqual({ kind: 'other', text: 'quarantine rate 5.0%' });
    expect(topAlert([])).toBeNull();
    expect(topAlert([other])).toBe(other);
  });
  it('shows the steady note only for the tenure A4 alert', () => {
    expect(steadyApplies(m.alerts)).toBe(m.alerts.some((a) => a.rule === 'A4' && a.subject === 'tenure_months'));
    expect(steadyApplies([])).toBe(false);
  });
});

describe('highest PSI per run', () => {
  const h = psiHistory(trend.runs, m.bands);
  it('keeps every scoring run, oldest first, with its alerts', () => {
    expect(h.points.map((p) => p.y)).toEqual(trend.runs.map((r) => r.max_psi));
    expect(h.alerts).toEqual(trend.runs.map((r) => r.alerts_raised));
    expect(h.labels[0].label).toBe(trend.runs[0].as_of_date.slice(5));
  });
  it('marks each change of scoring model, staggering close labels', () => {
    const changes = trend.runs.flatMap((r, i) => (i && r.model_version !== trend.runs[i - 1].model_version ? [{ x: i, version: r.model_version }] : []));
    expect(h.switches.map(({ x, version }) => ({ x, version }))).toEqual(changes);
    expect(h.switches.length).toBeGreaterThan(0);
    h.switches.forEach((s, i) => {
      expect(s.anchor).toBe(s.x === h.points.length - 1 ? 'start' : 'end');
      const prev = h.switches[i - 1];
      expect(s.row).toBe(prev && prev.anchor === s.anchor && s.x - prev.x < 3 ? prev.row + 1 : 0);
    });
  });
  it('tones each point by band and finds the first critical run', () => {
    h.spots.forEach((s) => expect(s.tone).toBe(s.y > m.bands.psi.critical ? 'coral' : s.y >= m.bands.psi.warning ? 'amber' : 'teal'));
    const first = trend.runs.find((r) => (r.max_psi ?? 0) > m.bands.psi.critical)!;
    expect(h.firstCritical).toEqual({ date: first.as_of_date, feature: first.max_psi_feature });
    expect(h.yMax).toBeGreaterThanOrEqual(Math.max(...h.points.map((p) => p.y)));
  });
});

describe('prediction drift, schema and quarantine', () => {
  it('relates the flagged share to its reference and the run scored count', () => {
    const p = predictionDrift(m, trend.runs);
    expect(p.ratio).toBeCloseTo(m.prediction.flagged_share! / m.prediction.flagged_share_reference!, 12);
    expect(p.scored).toBe(trend.runs.find((r) => r.run_id === m.run_id)!.customers_scored);
  });
  it('prints rates as percentages and gives the quarantine rate its warning band', () => {
    const rows = schemaRows(m);
    expect(rows.reduce((n, r) => n + r.subjects.length, 0)).toBe(m.schema.length);
    expect(rows.flatMap((r) => r.subjects)).toEqual(m.schema.map((r) => r.subject));
    rows.filter((r) => r.subjects.length > 1).forEach((r) => {
      expect(r.metric).toBe('unseen_share');
      const same = m.schema.filter((x) => r.subjects.includes(String(x.subject)) && x.metric === r.metric);
      expect(new Set(same.map((x) => `${x.value}/${x.reference}/${x.status}`)).size).toBe(1);
    });
    const q = rows.find((r) => r.metric === 'quarantine_rate')!;
    expect(q).toMatchObject({ unit: 'pct', reference: null, band: m.bands.quarantine_rate.warning });
    expect(rows.find((r) => r.metric === 'column_added')!.unit).toBe('count');
    expect(rows.filter((r) => r.metric.endsWith('_share')).every((r) => r.unit === 'pct' && r.band === null)).toBe(true);
  });
  it('lists the first refused rows with their failed checks', () => {
    const rows = refusedRows(m, 3);
    expect(rows).toHaveLength(Math.min(3, m.quarantine.rows.length));
    expect(rows[0].row).toBe(m.quarantine.rows[0].row_number);
    expect(rows[0].checks[0].column).toBeTruthy();
    expect(quarantineShare(m)).toBeCloseTo(m.quarantine.rows_quarantined / m.quarantine.rows_received, 12);
    expect([plainValue('4.0'), plainValue('-1.0'), plainValue('abc'), plainValue(null), plainValue('')]).toEqual(['4', '-1', 'abc', 'null', '']);
  });
});

describe('graded cohorts', () => {
  const rows = cohortRows(cohorts, m.bands);
  it('draws each cohort against its own model reference, warning_drop below it', () => {
    expect(rows).toHaveLength(cohorts.cohorts.length);
    rows.forEach((r, i) => {
      const c = cohorts.cohorts[i];
      expect(r.model).toBe(c.model_version);
      expect(r.refRecall).toBe(c.ref_recall);
      expect(r.warnRecall).toBeCloseTo(c.ref_recall! - m.bands.performance.warning_drop, 12);
      expect(r.status).toBe(c.status);
    });
    expect(new Set(rows.map((r) => r.refRecall)).size).toBeGreaterThan(1);
  });
  it('flags the rows where the scoring model changed and the warned cohorts', () => {
    expect(rows.filter((r) => r.modelChanged).map((r) => r.model)).toEqual(
      cohorts.cohorts.filter((c, i) => i && c.model_version !== cohorts.cohorts[i - 1].model_version).map((c) => c.model_version));
    expect(warnedCohorts(rows).map((r) => r.date)).toEqual(cohorts.cohorts.filter((c) => c.status !== 'none').map((c) => c.as_of_date));
    expect(cohortMax(rows)).toBeGreaterThanOrEqual(0.6);
  });
  it('lists one reference per scoring model with its basis', () => {
    const refs = cohortReferences(cohorts.cohorts);
    expect(refs.map((r) => r.model)).toEqual([...new Set(cohorts.cohorts.map((c) => c.model_version))]);
    refs.forEach((r) => {
      const c = cohorts.cohorts.find((x) => x.model_version === r.model)!;
      expect(r).toEqual({ model: c.model_version, recall: c.ref_recall, precision: c.ref_precision, n: c.ref_n_samples ?? null, churners: c.ref_n_churned ?? null, flagged: c.ref_flagged ?? null, caught: c.ref_true_positives ?? null });
      if (r.caught !== null && r.churners) expect(r.recall).toBeCloseTo(r.caught / r.churners, 12);
    });
  });
  it('gives the production reference its basis and the latest cohort its grade', () => {
    const ref = productionReference(m, model.production!.version)!;
    expect(ref.model).toBe(model.production!.version);
    expect(ref.recall).toBeCloseTo(ref.caught! / ref.churners!, 12);
    const l = latestCohort(cohorts)!;
    const c = cohorts.cohorts.find((x) => x.cohort_run_id === cohorts.latest_labels!.cohort_run_id)!;
    expect(l).toMatchObject({ date: c.as_of_date, model: c.model_version, labelled: c.n_labelled, auc_roc: cohorts.latest_labels!.auc_roc });
    expect(latestCohort({ ...cohorts, latest_labels: null })).toBeNull();
  });
});

describe('run heartbeat', () => {
  const hb = heartbeat(m);
  it('orders the runs newest first and counts each level', () => {
    expect(hb.newest).toHaveLength(m.heartbeat.runs.length);
    expect(hb.newest[0].startedAt >= hb.newest[hb.newest.length - 1].startedAt).toBe(true);
    expect(hb.oldest[0]).toBe(hb.newest[hb.newest.length - 1]);
    expect(Object.values(hb.levels).reduce((a, b) => a + b, 0)).toBe(m.heartbeat.runs.length);
    expect(hb.completed + hb.failed).toBeLessThanOrEqual(m.heartbeat.runs.length + hb.failed);
    expect(runShort('20261218-165238_scoring_50b64a2c')).toBe('50b64a2c');
  });
});

describe('registry: the same model file under a new version', () => {
  it('names the versions whose model.ubj sha256 equals the version registered before them', () => {
    const rows = [...model.registry].sort((a, b) => a.registered_at.localeCompare(b.registered_at));
    const want = rows.filter((r, i) => i > 0 && r.model_sha256 === rows[i - 1].model_sha256).map((r) => r.version);
    expect(sameFileVersions(model.registry)).toEqual(want);
    expect(want.length).toBeGreaterThan(0); // the snapshot: v3.0.1 and v3.0.2 kept v3.0.0's file
    const fresh = model.registry.map((r, i) => ({ ...r, model_sha256: `sha${i}` }));
    expect(sameFileVersions(fresh)).toEqual([]);
  });
});
