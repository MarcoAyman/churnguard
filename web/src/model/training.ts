/** Training story (spec 8.3): pure mappers from /api/training, /api/eda and /api/model. Only plain arithmetic on
 * body fields (shares, sums, differences); every number on the page starts in a body. */
import type { EdaBody, MetricSet, ModelBody, Row, Scalar, TrainingBody } from '../api/types';

const num = (v: Scalar | undefined): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const str = (v: Scalar | undefined): string => (v === null || v === undefined ? '' : String(v));
const yes = (v: Scalar | undefined): boolean => v === true || v === 'True' || v === 'true';

/** The short id the console prints for a run folder name: its last part after the final underscore. */
export const shortRun = (runId: string): string => runId.slice(runId.lastIndexOf('_') + 1);

// ---------------------------------------------------------------- 1 cleaning

export interface LeakFacts {
  rowsRead: number; copiesRemoved: number; customersKept: number; keptShare: number;
  families: number; sizes: { size: number; count: number }[];
  exactCopiesRemoved: number; exactPairsKept: number; nearPairsKept: number; crossSplitPairs: number;
}

export function leakFacts(t: TrainingBody): LeakFacts {
  const m = t.cleaning.metrics;
  const report = t.cleaning.report;
  const rowsRead = num(m.rows_in) ?? 0;
  const kept = num(m.rows_out) ?? 0;
  const sizes = Object.entries(report?.families.sizes ?? {})
    .map(([size, count]) => ({ size: Number(size), count }))
    .sort((a, b) => a.size - b.size);
  return {
    rowsRead, copiesRemoved: num(m.copies_removed) ?? 0, customersKept: kept, keptShare: rowsRead ? kept / rowsRead : 0,
    families: report?.families.count ?? num(m.families) ?? 0, sizes,
    exactCopiesRemoved: num(m.exact_copies_removed) ?? 0, exactPairsKept: num(m.exact_pairs_kept) ?? 0,
    nearPairsKept: num(m.near_pairs_kept) ?? 0, crossSplitPairs: num(m.cross_split_pairs) ?? 0,
  };
}

export interface StepRow { step: string; column: string; rule: string; rows: number; key: boolean }

/** cleaning_steps.csv with the per-column clip steps folded into one row (they share one rule). The family
 * de-duplication is the key step: the leak fix. */
export function cleaningSteps(t: TrainingBody): { rows: StepRow[]; clipColumns: number } {
  const rows: StepRow[] = [];
  let clip: StepRow | null = null;
  let clipColumns = 0;
  for (const r of t.cleaning.steps) {
    const step = str(r.step);
    const rowsAffected = num(r.rows_affected) ?? 0;
    if (step === 'clip') {
      clipColumns += 1;
      if (!clip) {
        clip = { step, column: '', rule: '', rows: 0, key: false };
        rows.push(clip);
      }
      clip.rows += rowsAffected;
      continue;
    }
    rows.push({ step, column: str(r.column), rule: str(r.rule), rows: rowsAffected, key: step === 'dedupe_families' });
  }
  return { rows, clipColumns };
}

export interface SplitRow { split: string; rows: number; churned: number; churnRate: number; tenure0: number; scoreable: number; scoreableChurned: number }
export const splitRows = (t: TrainingBody): SplitRow[] =>
  t.cleaning.splits.map((r) => ({
    split: str(r.split), rows: num(r.rows) ?? 0, churned: num(r.churned) ?? 0, churnRate: num(r.churn_rate) ?? 0,
    tenure0: num(r.tenure0_rows) ?? 0, scoreable: num(r.scoreable_rows) ?? 0, scoreableChurned: num(r.scoreable_churned) ?? 0,
  }));

// ---------------------------------------------------------------- 2 exploration

export interface NumericTest {
  feature: string; p: number; d: number; band: string; skewness: number; transform: string; signal: string;
  meanChurn: number; meanStay: number; dropCandidate: boolean;
}

const dropSet = (t: TrainingBody) => new Set(t.eda.drop_candidates.map((r) => str(r.feature)));

/** Numeric tests, strongest effect first (|Cohen's d|, then name). */
export function numericTests(t: TrainingBody): NumericTest[] {
  const drop = dropSet(t);
  return t.eda.numeric
    .map((r) => ({
      feature: str(r.feature), p: num(r.p_value) ?? 1, d: num(r.cohens_d) ?? 0, band: str(r.d_band), skewness: num(r.skewness) ?? 0,
      transform: str(r.transform_suggestion), signal: str(r.signal), meanChurn: num(r.mean_churn) ?? 0, meanStay: num(r.mean_stay) ?? 0,
      dropCandidate: drop.has(str(r.feature)),
    }))
    .sort((a, b) => Math.abs(b.d) - Math.abs(a.d) || a.feature.localeCompare(b.feature));
}

export interface CategoricalTest { feature: string; p: number; v: number; band: string; levels: number; decision: string; passesRule: boolean; dropCandidate: boolean }

/** Categorical tests, strongest Cramer's V first, with the stage 3 decision taken for each column. */
export function categoricalTests(t: TrainingBody, rule: number): CategoricalTest[] {
  const drop = dropSet(t);
  const decided = new Map(t.features.decisions.map((r) => [str(r.feature), str(r.decision)]));
  return t.eda.categorical
    .map((r) => {
      const v = num(r.cramers_v) ?? 0;
      return {
        feature: str(r.feature), p: num(r.p_value) ?? 1, v, band: str(r.v_band), levels: num(r.n_levels) ?? 0,
        decision: decided.get(str(r.feature)) ?? '', passesRule: v >= rule, dropCandidate: drop.has(str(r.feature)),
      };
    })
    .sort((a, b) => b.v - a.v || a.feature.localeCompare(b.feature));
}

/** The scale end of an effect bar: a little headroom over the largest value (and over a rule line, if any). */
export const effectScale = (values: number[], rule = 0): number => Math.max(rule, ...values.map(Math.abs)) * 1.25 || 1;

export interface DropSummary { count: number; numeric: string[]; categorical: string[]; maxVif: number | null; maxVifFeature: string; vifFlagged: number; vifColumns: number }
export function dropSummary(t: TrainingBody): DropSummary {
  const rows = t.eda.drop_candidates;
  const vif = t.eda.vif.map((r) => ({ feature: str(r.feature), vif: num(r.vif) ?? 0, flag: yes(r.flag) }));
  const top = vif.reduce<{ feature: string; vif: number } | null>((a, r) => (!a || r.vif > a.vif ? r : a), null);
  return {
    count: rows.length,
    numeric: rows.filter((r) => r.kind === 'numeric').map((r) => str(r.feature)),
    categorical: rows.filter((r) => r.kind === 'categorical').map((r) => str(r.feature)),
    maxVif: num(t.eda.metrics.max_vif) ?? top?.vif ?? null, maxVifFeature: top?.feature ?? '',
    vifFlagged: vif.filter((r) => r.flag).length, vifColumns: vif.length,
  };
}

export interface TenureRow { label: { from: number; to: number } | null; n: number; churned: number; rate: number }

/** Churn by tenure segment on the training split, then the rows with no tenure (in no segment), so the counts add
 * up to the training split. */
export function tenureRows(eda: EdaBody): { rows: TenureRow[]; total: number; churned: number } {
  const rows: TenureRow[] = eda.tenure_segments.map((s) => ({ label: { from: s.tenure_from, to: s.tenure_to }, n: s.n, churned: s.churned, rate: s.churn_rate }));
  const u = eda.tenure_unknown;
  if (u && u.n > 0) rows.push({ label: null, n: u.n, churned: u.churned, rate: u.churned / u.n });
  return { rows, total: rows.reduce((a, r) => a + r.n, 0), churned: rows.reduce((a, r) => a + r.churned, 0) };
}

/** How many times the average churn rate a rate is (tenure 0 against the whole training split). */
export const timesAverage = (rate: number | null, average: number | null): number | null =>
  rate === null || !average ? null : rate / average;

// ---------------------------------------------------------------- 3 decisions and features

export interface EngineeredRow {
  feature: string; family: string; formula: string; reason: string; d: number | null; p: number | null; band: string;
  signal: string; constant: boolean; notSignificant: boolean;
}

/** feature_dictionary.csv joined with engineered_feature_tests.csv. "Not significant" = the effect size alone would
 * rate it, but the stage's significance test pulls the signal down to negligible (it is kept, and said so). */
export function engineeredRows(t: TrainingBody): EngineeredRow[] {
  const tests = new Map(t.features.tests.map((r) => [str(r.feature), r]));
  return t.features.dictionary.map((r) => {
    const test: Row | undefined = tests.get(str(r.feature));
    const band = str(test?.d_band);
    const signal = str(test?.signal);
    const constant = yes(test?.constant);
    return {
      feature: str(r.feature), family: str(r.family), formula: str(r.formula), reason: str(r.business_reason),
      d: num(test?.cohens_d), p: num(test?.p_value), band, signal, constant,
      notSignificant: !constant && band !== '' && band !== 'negligible' && signal === 'negligible',
    };
  });
}

export const families = (rows: EngineeredRow[]): string[] => [...new Set(rows.map((r) => r.family))];

/** The columns stage 3 target-encodes (decision target_encode). */
export const targetEncoded = (t: TrainingBody): string[] =>
  t.features.decisions.filter((r) => r.decision === 'target_encode').map((r) => str(r.feature));

// ---------------------------------------------------------------- 4 training

export interface Param { name: string; value: Scalar }
export const params = (t: TrainingBody): Param[] =>
  Object.entries(t.model.params?.params ?? {}).map(([name, value]) => ({ name, value }));

/** A parameter value as the run folder means it: integers whole, small rates with four decimals. */
export function fmtParam(v: Scalar): string {
  if (typeof v !== 'number') return str(v);
  if (Number.isInteger(v)) return String(v);
  return v.toFixed(Math.abs(v) < 0.1 ? 4 : 3);
}

export interface CurveFacts {
  threshold: number; floor: number; recall: number; precision: number; flagged: number; points: number;
  recallLine: { x: number; y: number }[]; precisionLine: { x: number; y: number }[];
}

/** The validation threshold curve and the point the stage picked (the curve row nearest the decision threshold). */
export function curveFacts(t: TrainingBody): CurveFacts | null {
  const th = t.model.thresholds;
  const curve = [...t.model.curve].sort((a, b) => a.threshold - b.threshold);
  if (!th || !curve.length) return null;
  const at = curve.reduce((a, r) => (Math.abs(r.threshold - th.decision_threshold) < Math.abs(a.threshold - th.decision_threshold) ? r : a));
  return {
    threshold: th.decision_threshold, floor: th.medium_floor, recall: at.recall, precision: at.precision, flagged: at.flagged, points: curve.length,
    recallLine: curve.map((r) => ({ x: r.threshold, y: r.recall })),
    precisionLine: curve.map((r) => ({ x: r.threshold, y: r.precision })),
  };
}

export interface ShapBar { feature: string; value: number; share: number; engineered: boolean }
export function shapBars(t: TrainingBody, model?: ModelBody | null): ShapBar[] {
  const top = t.model.shap?.top ?? model?.shap?.top ?? [];
  const engineered = new Set(t.features.dictionary.map((r) => str(r.feature)));
  const max = Math.max(0, ...top.map((r) => r.mean_abs_shap));
  return top.map((r) => ({ feature: r.feature, value: r.mean_abs_shap, share: max ? r.mean_abs_shap / max : 0, engineered: engineered.has(r.feature) }));
}

export interface FitFacts { trainAuc: number | null; valAuc: number | null; gap: number | null; trees: number | null; seconds: number | null; trainRows: number | null; valRows: number | null }
export function fitFacts(t: TrainingBody): FitFacts {
  const m = t.model.metrics;
  return {
    trainAuc: t.model.train_val.train_auc ?? num(m.train_auc), valAuc: num(m.val_auc) ?? t.registry.sets.val?.auc_roc ?? null,
    gap: t.model.train_val.auc_gap ?? num(m.auc_gap), trees: num(m.n_trees),
    seconds: t.model.duration_ms === null ? null : t.model.duration_ms / 1000,
    trainRows: num(t.features.metrics.train_rows) ?? num(t.cleaning.metrics.train_rows),
    valRows: t.registry.sets.val?.n_samples ?? num(t.cleaning.metrics.val_rows),
  };
}

// ---------------------------------------------------------------- 5 gates, test set, registry

export interface GateCard { name: string; value: number; limit: number; passed: boolean }
export const gateCards = (t: TrainingBody): GateCard[] => t.registry.gates?.gates ?? [];

export interface OverfitWarning { name: string; value: number; limit: number; message: string }
export const overfitWarnings = (t: TrainingBody): OverfitWarning[] => t.registry.gates?.warnings ?? [];

export type SetKey = 'val' | 'val_scoreable' | 'test' | 'test_scoreable';
export const SET_KEYS: SetKey[] = ['val', 'val_scoreable', 'test', 'test_scoreable'];
export interface SetRow { key: SetKey; m: MetricSet }
export const metricSets = (t: TrainingBody): SetRow[] =>
  SET_KEYS.flatMap((key) => (t.registry.sets[key] ? [{ key, m: t.registry.sets[key]! }] : []));

export interface Bound { metric: 'recall' | 'precision'; value: number; bound: number; met: boolean; shortfall: number; hits: number; of: number }

/** The held-out test set against the validation gates for recall and precision: the stage looks once and reports
 * a shortfall, it does not tune it away. `hits of of` is the count behind the metric. */
export function testBounds(t: TrainingBody): Bound[] {
  const test = t.registry.sets.test;
  if (!test) return [];
  return gateCards(t)
    .filter((g): g is GateCard & { name: 'recall' | 'precision' } => g.name === 'recall' || g.name === 'precision')
    .map((g) => {
      const value = test[g.name];
      return {
        metric: g.name, value, bound: g.limit, met: value >= g.limit, shortfall: Math.max(0, g.limit - value),
        hits: test.true_positives, of: g.name === 'recall' ? test.n_churned : test.true_positives + test.false_positives,
      };
    });
}

export interface CostFacts { model: number; nobody: number; reduction: number; fn: number; fp: number }

/** Cost on a test subset with the registered cost weights (missed churner / wasted call), against flagging nobody. */
export function costFacts(t: TrainingBody, model: ModelBody | null, subset: 'all' | 'scoreable'): CostFacts | null {
  const fn = model?.production?.cost_fn_eur;
  const fp = model?.production?.cost_fp_eur;
  const rows = t.registry.costs.filter((r) => r.split === 'test' && r.subset === subset);
  const row = (fn !== undefined && fp !== undefined ? rows.find((r) => r.weights === `${fn}/${fp}`) : undefined) ?? rows[0];
  if (!row) return null;
  const [rf, rp] = str(row.weights).split('/').map(Number);
  return { model: num(row.model_cost) ?? 0, nobody: num(row.nobody_churns_cost) ?? 0, reduction: (num(row.reduction_pct) ?? 0) / 100, fn: fn ?? rf, fp: fp ?? rp };
}

export interface RegistryFacts { version: string; registeredStage: string; stageNow: string; promotedAt: string | null; registeredAt: string | null }

/** Where the model is now: registry.stage_now, else the registry row of the same version (model body); the
 * manifest's registered_stage is only the stage at registration. */
export function registryFacts(t: TrainingBody, model: ModelBody | null): RegistryFacts {
  const version = t.model_version ?? '';
  const row = model?.registry.find((r) => r.version === version);
  const registeredStage = str(t.registry.metrics.registered_stage);
  return {
    version, registeredStage, stageNow: t.registry.stage_now ?? row?.stage ?? registeredStage,
    promotedAt: row?.promoted_at ?? null, registeredAt: row?.registered_at ?? null,
  };
}

export interface GoldenFacts {
  /** own: this run's golden check; reproduced: a later run re-trained the version and compared it */
  kind: 'own' | 'reproduced';
  status: string | null; compared: number | null; passed: number | null; failed: number | null;
  path: string | null; runId: string | null; byProject: boolean; tone: 'teal' | 'dim' | 'coral';
}

/** The golden check to show. The production run may have trained its version before the golden file was pinned
 * (no_golden): then a later training run that re-trained the same version against the pinned file speaks for
 * it, named as the Run project when it is one. */
export function goldenFacts(t: TrainingBody, project: string | null): GoldenFacts {
  const own = t.registry.golden;
  const rep = t.registry.golden_reproduced ?? null;
  const tone = (status: string | null, failed: number | null) =>
    status === 'match' && !failed ? 'teal' : status === 'no_golden' ? 'dim' : 'coral';
  if (own.status === 'no_golden' && rep) {
    return {
      kind: 'reproduced', status: rep.status, compared: rep.compared, passed: rep.passed, failed: rep.failed,
      path: own.golden, runId: rep.run_id, byProject: rep.run_id === project, tone: tone(rep.status, rep.failed),
    };
  }
  return {
    kind: 'own', status: own.status, compared: own.compared, passed: null, failed: null,
    path: own.golden, runId: null, byProject: false, tone: tone(own.status, null),
  };
}
