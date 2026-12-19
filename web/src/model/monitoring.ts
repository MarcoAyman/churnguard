/** Monitoring.dc.html derivations: plain arithmetic on /api/monitoring, /api/cohorts, /api/model and /api/trend
 * fields (counts, shares, scales, the model switch points). Nothing here invents a number. */
import type { Alert, Cohort, CohortsBody, DriftRow, HeartbeatRun, ModelBody, MonitoringBody, TrendRun } from '../api/types';
import type { Point } from './charts';

export type Tone = 'teal' | 'amber' | 'coral' | 'ice';
type Bands = MonitoringBody['bands'];

/** The status words the chips print: monitor statuses (none, warning, critical) and run levels (ok, warn, critical). */
export function statusWord(status: string | null | undefined): string {
  switch ((status ?? '').toLowerCase()) {
    case 'none':
    case 'ok':
      return 'OK';
    case 'warning':
    case 'warn':
      return 'WARN';
    case 'critical':
      return 'CRITICAL';
    case 'error':
      return 'ERROR';
    case '':
      return 'NONE';
    default:
      return (status as string).toUpperCase();
  }
}

export const psiTone = (status: string): Tone => (status === 'critical' ? 'coral' : status === 'warning' ? 'amber' : 'ice');

/** Inputs per PSI status: the banner's "1 of 18 inputs". */
export function inputCounts(drift: DriftRow[]) {
  return {
    total: drift.length,
    critical: drift.filter((d) => d.status === 'critical').length,
    warning: drift.filter((d) => d.status === 'warning').length,
  };
}

const ceilTenth = (v: number) => Math.ceil(v * 10 - 1e-9) / 10;
/** The PSI axis: 0 to 0.5, or to the next tenth above the largest value. */
export const psiMax = (values: number[]): number => Math.max(0.5, ceilTenth(Math.max(0, ...values)));

/** The fewest and most rows a PSI was measured on (inputs differ by their missing values). */
export function rowsRange(drift: DriftRow[]): { min: number; max: number } | null {
  if (!drift.length) return null;
  const n = drift.map((d) => d.n_rows);
  return { min: Math.min(...n), max: Math.max(...n) };
}

/** The inputs that raised nothing, and the highest PSI among them ("the other 17 inputs are all below 0.09"). */
export function quietInputs(drift: DriftRow[]): { count: number; max: number | null } {
  const quiet = drift.filter((d) => d.status !== 'critical' && d.status !== 'warning');
  return { count: quiet.length, max: quiet.length ? Math.max(...quiet.map((d) => d.psi)) : null };
}

/** The banner's alert: the first critical one, else the first. */
export const topAlert = (alerts: Alert[]): Alert | null => alerts.find((a) => a.level === 'critical') ?? alerts[0] ?? null;

export type Headline =
  | { kind: 'drift'; feature: string; psi: number; band: 'critical' | 'warning'; bandValue: number }
  | { kind: 'other'; text: string };

/** A PSI alert on one input reads as "<input> has drifted"; any other alert prints its own message without the
 * "A4 critical:" prefix. */
export function alertHeadline(alert: Alert, drift: DriftRow[], bands: Bands): Headline {
  const row = drift.find((d) => d.feature === alert.subject);
  if (row && (row.status === 'critical' || row.status === 'warning')) {
    return { kind: 'drift', feature: row.feature, psi: row.psi, band: row.status, bandValue: bands.psi[row.status] };
  }
  return { kind: 'other', text: alert.message.replace(/^\w+ (?:warn|warning|critical): /, '') };
}

/** The steady-scenario note explains one alert: tenure PSI raising A4 (the simulated base ages a month per file). */
export const STEADY_FEATURE = 'tenure_months';
export const steadyApplies = (alerts: Alert[]): boolean => alerts.some((a) => a.rule === 'A4' && a.subject === STEADY_FEATURE);

export interface PsiHistory {
  points: Point[];
  labels: { x: number; label: string }[];
  yMax: number;
  switches: { x: number; version: string; row: number; anchor: 'start' | 'end' }[];
  spots: { x: number; y: number; tone: Tone }[];
  alerts: number[];
  rows: TrendRun[];
  firstCritical: { date: string; feature: string | null } | null;
  staysAbove: boolean;
}

/** The highest PSI per scoring run (oldest first), its band tones, alerts per run and where the scoring model changed. */
export function psiHistory(runs: TrendRun[], bands: Bands): PsiHistory {
  const sorted = [...runs].filter((r) => r.max_psi !== null)
    .sort((a, b) => a.as_of_date.localeCompare(b.as_of_date) || a.completed_at.localeCompare(b.completed_at));
  const points = sorted.map((r, x) => ({ x, y: r.max_psi as number }));
  // A switch label sits left of its line, except on the newest run (right of it, in the chart's free margin); two
  // labels on the same side within three runs of each other are staggered by one row.
  const switches: PsiHistory['switches'] = [];
  sorted.forEach((r, x) => {
    const prev = sorted[x - 1];
    if (prev && r.model_version && prev.model_version && r.model_version !== prev.model_version) {
      const last = switches[switches.length - 1];
      const anchor = x === sorted.length - 1 ? 'start' : 'end';
      switches.push({ x, version: r.model_version, anchor, row: last && last.anchor === anchor && x - last.x < 3 ? last.row + 1 : 0 });
    }
  });
  const firstIndex = sorted.findIndex((r) => (r.max_psi as number) > bands.psi.critical);
  return {
    points,
    labels: sorted.map((r, x) => ({ x, label: r.as_of_date.slice(5, 10) })),
    yMax: psiMax(points.map((p) => p.y)),
    switches,
    spots: points.map((p) => ({ ...p, tone: p.y > bands.psi.critical ? 'coral' : p.y >= bands.psi.warning ? 'amber' : 'teal' })),
    alerts: sorted.map((r) => r.alerts_raised),
    rows: sorted,
    firstCritical: firstIndex < 0 ? null : { date: sorted[firstIndex].as_of_date, feature: sorted[firstIndex].max_psi_feature },
    staysAbove: firstIndex >= 0 && sorted.slice(firstIndex).every((r) => (r.max_psi as number) > bands.psi.critical),
  };
}

/** Prediction drift with the share of flagged customers against its reference, and the run's scored count. */
export function predictionDrift(m: MonitoringBody, trend: TrendRun[]) {
  const p = m.prediction;
  const run = trend.find((r) => r.run_id === m.run_id) ?? null;
  const ratio = p.flagged_share !== null && p.flagged_share_reference ? p.flagged_share / p.flagged_share_reference : null;
  return { ...p, ratio, scored: run?.customers_scored ?? m.heartbeat.runs.find((r) => r.run_id === m.run_id)?.customers_scored ?? null };
}

export interface SchemaRow {
  subject: string; subjects: string[]; metric: string; value: number | null; reference: number | null; unit: 'pct' | 'count'; band: number | null; status: string;
}

/** Schema drift rows: rates and shares print as percentages; the quarantine rate's reference is its warning band.
 * Rows of one metric with the same value, reference and status fold into one row that names all their subjects
 * (five categorical columns with no unseen category read as one line). */
export function schemaRows(m: MonitoringBody): SchemaRow[] {
  const num = (v: unknown) => (typeof v === 'number' ? v : null);
  const rows: SchemaRow[] = m.schema.map((r) => {
    const metric = String(r.metric);
    return {
      subject: String(r.subject),
      subjects: [String(r.subject)],
      metric,
      value: num(r.value),
      reference: num(r.reference),
      unit: /_(rate|share)$/.test(metric) ? 'pct' : 'count',
      band: metric === 'quarantine_rate' && r.reference === null ? m.bands.quarantine_rate.warning : null,
      status: String(r.status ?? 'none'),
    };
  });
  const out: SchemaRow[] = [];
  for (const r of rows) {
    const prev = out[out.length - 1];
    if (prev && r.metric === 'unseen_share' && prev.metric === r.metric && prev.value === r.value && prev.reference === r.reference && prev.status === r.status) {
      prev.subjects.push(r.subject);
    } else {
      out.push(r);
    }
  }
  return out;
}

/** "4.0" prints as 4; anything that is not a number stays as written. */
export function plainValue(v: unknown): string {
  if (v === null || v === undefined) return 'null';
  const s = String(v);
  const n = Number(s);
  return s.trim() !== '' && Number.isFinite(n) ? String(n) : s;
}

export interface RefusedRow { row: number; customer: string; checks: { column: string; value: string; check: string }[] }

/** The first refused rows, each with the contract checks it failed. */
export function refusedRows(m: MonitoringBody, n: number): RefusedRow[] {
  return m.quarantine.rows.slice(0, n).map((r) => ({
    row: r.row_number,
    customer: r.customer_id,
    checks: (Array.isArray(r.failed_checks) ? (r.failed_checks as Record<string, unknown>[]) : []).map((c) => ({
      column: String(c.column ?? ''), value: plainValue(c.value), check: String(c.check ?? ''),
    })),
  }));
}

export const quarantineShare = (m: MonitoringBody): number | null =>
  m.quarantine.rows_received ? m.quarantine.rows_quarantined / m.quarantine.rows_received : null;

export interface CohortRow {
  id: string; date: string; model: string | null; modelChanged: boolean; labelled: number; churned: number;
  tp: number; fp: number; fn: number; tn: number; recall: number | null; precision: number | null;
  refRecall: number | null; refPrecision: number | null; warnRecall: number | null; warnPrecision: number | null;
  cost: number; status: string; recallStatus: string; precisionStatus: string;
}

/** Each graded cohort against ITS OWN model's scoreable-test reference; the warning line sits warning_drop below it. */
export function cohortRows(body: CohortsBody, bands: Bands): CohortRow[] {
  const drop = bands.performance.warning_drop;
  const below = (ref: number | null | undefined) => (ref === null || ref === undefined ? null : Math.max(0, ref - drop));
  return body.cohorts.map((c, i) => ({
    id: c.cohort_run_id,
    date: c.as_of_date,
    model: c.model_version ?? null,
    modelChanged: i > 0 && (c.model_version ?? null) !== (body.cohorts[i - 1].model_version ?? null),
    labelled: c.n_labelled, churned: c.n_churned, tp: c.tp, fp: c.fp, fn: c.fn, tn: c.tn,
    recall: c.recall, precision: c.precision,
    refRecall: c.ref_recall ?? null, refPrecision: c.ref_precision ?? null,
    warnRecall: below(c.ref_recall), warnPrecision: below(c.ref_precision),
    cost: c.business_cost_eur,
    status: c.status ?? 'none', recallStatus: c.recall_status ?? 'none', precisionStatus: c.precision_status ?? 'none',
  }));
}

/** The cohort bars' axis: 0 to 0.6, or to the next tenth above the largest value or reference. */
export function cohortMax(rows: CohortRow[]): number {
  const values = rows.flatMap((r) => [r.recall, r.precision, r.refRecall, r.refPrecision]).filter((v): v is number => v !== null);
  return Math.max(0.6, ceilTenth(Math.max(0, ...values)));
}

export const warnedCohorts = (rows: CohortRow[]): CohortRow[] => rows.filter((r) => r.status === 'warning' || r.status === 'critical');

export interface Reference { model: string | null; recall: number | null; precision: number | null; n: number | null; churners: number | null; flagged: number | null; caught: number | null }

/** One reference per scoring model, in cohort order, with its basis when the body carries it. */
export function cohortReferences(cohorts: Cohort[]): Reference[] {
  const seen = new Map<string, Reference>();
  for (const c of cohorts) {
    const key = c.model_version ?? '';
    if (seen.has(key)) continue;
    seen.set(key, {
      model: c.model_version ?? null, recall: c.ref_recall ?? null, precision: c.ref_precision ?? null,
      n: c.ref_n_samples ?? null, churners: c.ref_n_churned ?? null, flagged: c.ref_flagged ?? null, caught: c.ref_true_positives ?? null,
    });
  }
  return [...seen.values()];
}

/** The production model's reference (the monitoring body), with its basis. */
export function productionReference(m: MonitoringBody, version: string | null): Reference | null {
  const r = m.reference;
  if (!r) return null;
  return { model: version, recall: r.recall, precision: r.precision, n: r.n_samples ?? null, churners: r.n_churned ?? null, flagged: r.flagged ?? null, caught: r.true_positives ?? null };
}

/** The newest graded cohort with the labels run's AUC and Brier. */
export function latestCohort(body: CohortsBody) {
  const l = body.latest_labels;
  if (!l) return null;
  const c = body.cohorts.find((x) => x.cohort_run_id === l.cohort_run_id) ?? null;
  return { ...l, date: c?.as_of_date ?? null, model: c?.model_version ?? null, labelled: c?.n_labelled ?? null };
}

export interface Beat { runId: string; type: HeartbeatRun['run_type']; status: HeartbeatRun['status']; level: string; startedAt: string; duration: number | null; run: HeartbeatRun }

/** The heartbeat newest first (the table) and oldest first (the strip), with a count per level. */
export function heartbeat(m: MonitoringBody) {
  const newest = [...m.heartbeat.runs].sort((a, b) => b.started_at.localeCompare(a.started_at)).map<Beat>((r) => ({
    runId: r.run_id, type: r.run_type, status: r.status, level: r.status === 'failed' ? 'FAILED' : statusWord(r.level), startedAt: r.started_at,
    duration: r.duration_seconds, run: r,
  }));
  const levels: Record<string, number> = {};
  for (const b of newest) levels[b.level] = (levels[b.level] ?? 0) + 1;
  return {
    newest, oldest: [...newest].reverse(), levels,
    completed: m.heartbeat.completed, failed: m.heartbeat.failed, lastFinished: m.heartbeat.last_finished,
  };
}

/** The 8-character id a run folder ends with (20261218-165238_scoring_50b64a2c gives 50b64a2c). */
export const runShort = (runId: string): string => runId.split('_').pop() ?? runId;

/** Versions that re-registered the model file of the version before them (equal model_sha256 in the registry). */
export function sameFileVersions(registry: ModelBody['registry']): string[] {
  const rows = [...registry].sort((a, b) => a.registered_at.localeCompare(b.registered_at));
  return rows.filter((r, i) => i > 0 && r.model_sha256 === rows[i - 1].model_sha256).map((r) => r.version);
}
