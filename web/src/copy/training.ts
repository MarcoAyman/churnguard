// web/src/copy/training.ts
/** Training story sentences (spec 8.3). Numbers always come in as arguments. */
import type { Bound, CostFacts, DropSummary, FitFacts, LeakFacts, NumericTest } from '../model/training';
import { fmtDec, fmtEur, fmtInt, fmtP, fmtPct, fmtSigned, fmtTs } from '../model/format';

const WORDS = ['Zero', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine', 'Ten', 'Eleven', 'Twelve', 'Thirteen', 'Fourteen',
  'Fifteen', 'Sixteen', 'Seventeen', 'Eighteen', 'Nineteen', 'Twenty'];
/** A count as a word at the start of a sentence ("Seventeen"), digits past twenty. */
export const word = (n: number): string => WORDS[n] ?? fmtInt(n);
const lower = (n: number): string => (WORDS[n] ? WORDS[n].toLowerCase() : fmtInt(n));
export const list = (items: string[]): string =>
  items.length <= 1 ? items.join('') : `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`;
const words = (s: string): string => s.replaceAll('_', ' ');

export const trainingCopy = {
  eyebrow: (runId: string) => `Training story · run ${runId}`,
  title: 'How the model was built, one decision at a time.',
  lead: 'Five stages turn a raw spreadsheet into a registered model. Each section shows the evidence the stage produced and the decision it led to. All figures are read from the run folder.',
  source: (version: string, run: string, project: string | null, reproduced: number | null = null) =>
    `This is run ${run}, the training run behind the production model ${version}.${
      project && project !== run
        ? reproduced === null
          ? ` The newest Run project, ${project}, trained the same version again; this page stays on the run that produced the model in production.`
          : ` The newest Run project, ${project}, re-trained the same version and matched all ${fmtInt(reproduced)} pinned golden values; this page stays on the run that produced the model in production.`
        : ''}`,
  sourceLatest: (run: string) => `No production model points to a run folder with all five stages, so this page shows the newest completed training run, ${run}.`,
  empty: 'No completed training run yet. Start one from Pipeline run.',

  // 1 cleaning
  s1: { eyebrow: 'Cleaning', title: 'The duplicate-customer leak', lead: 'Before anything is learned, the stage asks one question: is each row a different customer? It was not.' },
  rowsRead: 'Rows read',
  copiesRemoved: 'Copies removed',
  customersKept: 'Customers kept',
  leakAria: (kept: number, raw: number, removed: number) => `${fmtInt(kept)} of ${fmtInt(raw)} rows kept as unique customers; ${fmtInt(removed)} copies removed`,
  families: (f: LeakFacts) =>
    `${fmtInt(f.families)} families were found: ${list(f.sizes.map((s) => `${fmtInt(s.count)} with ${s.size} rows`))}. ${fmtInt(f.exactCopiesRemoved)} of the removed copies were exact duplicates, the rest near-identical. After the fix ${fmtInt(f.exactPairsKept)} exact pairs remain; the cleaning report also lists ${fmtInt(f.nearPairsKept)} near pairs kept and ${fmtInt(f.crossSplitPairs)} cross-split pairs.`,
  levelNote: (level: string | null) =>
    level === 'warn' ? 'The stage ends in WARN on purpose, so the leak is never silent.' : 'The stage ended without a warning.',
  stepsCaption: 'Cleaning steps',
  stepCols: { step: 'Step', column: 'Column', rule: 'Rule', rows: 'Rows' },
  clipColumn: (n: number) => `${fmtInt(n)} numeric columns`,
  clipRule: 'clip to valid range',
  splitsCaption: 'The three splits',
  splitCols: { split: 'Split', rows: 'Rows', churned: 'Churned', rate: 'Churn rate', tenure0: 'Tenure 0', scoreable: 'Scoreable' },
  splitName: (split: string) => ({ train: 'train', val: 'validation', test: 'test' })[split] ?? split,
  splitNote: 'Stratified on churn. The split happens after de-duplication, so no customer sits on two sides. Scoreable rows are the ones the scoring stage would score: customers with no tenure or no order yet get an onboarding call instead.',

  // 2 exploration
  s2: {
    eyebrow: 'Exploration', title: 'Which signals are real?',
    lead: (rows: number) => `Every numeric column gets a Mann-Whitney U test and Cohen's d; every category gets a chi-square test and Cramér's V. Measured on the ${fmtInt(rows)} training rows only.`,
  },
  numericCaption: 'Numeric tests, strongest effect first',
  numCols: { feature: 'Feature', p: 'p-value', d: "Cohen's d", band: 'Effect', skew: 'Skewness', transform: 'Transform' },
  dropMark: 'drop candidate',
  categoricalCaption: "Categorical tests, strongest Cramér's V first",
  catCols: { feature: 'Feature', p: 'p-value', v: "Cramér's V", decision: 'Decision' },
  decision: (d: string) => ({ target_encode: 'target encode', one_hot: 'one-hot', passthrough: 'passthrough' })[d] ?? words(d),
  ruleLegend: (rule: number) => `Dashed line: the target-encoding rule, V of ${fmtDec(rule, 2)} or more.`,
  ruleMark: (rule: number) => `rule ${fmtDec(rule, 2)}`,
  testsSay: 'What the tests say',
  dominates: (top: NumericTest, large: number) => [
    `${top.feature} dominates.`,
    ` Churners average ${fmtDec(top.meanChurn, 1)}, customers who stay ${fmtDec(top.meanStay, 1)}. ${large === 1 ? 'That is the only large effect' : `It is one of ${fmtInt(large)} large effects`} (d ${fmtSigned(top.d, 2)}).`,
  ] as const,
  encodingRule: (rule: number, passing: number, total: number) => [
    'The encoding rule.',
    ` A category with Cramér's V of ${fmtDec(rule, 2)} or more is target encoded; below that it is one-hot encoded or, for an ordered tier, kept as a number. ${word(passing)} of ${lower(total)} columns pass the line.`,
  ] as const,
  drops: (d: DropSummary) =>
    `${word(d.count)} columns fail both tests (no significant difference and a negligible effect). They are flagged as drop candidates but kept: trees ignore weak features.`,
  dropRule: (rule: string) => `rule: ${rule}`,
  vif: (d: DropSummary) =>
    d.vifFlagged === 0
      ? `Max VIF is ${fmtDec(d.maxVif, 2)} (${d.maxVifFeature}); none of the ${fmtInt(d.vifColumns)} numeric columns is flagged, so there is no collinearity problem.`
      : `Max VIF is ${fmtDec(d.maxVif, 2)} (${d.maxVifFeature}); ${fmtInt(d.vifFlagged)} of ${fmtInt(d.vifColumns)} numeric columns are flagged for collinearity.`,
  balance: 'Class balance',
  balanceAria: (churned: number, rows: number) => `${fmtInt(churned)} churners and ${fmtInt(rows - churned)} customers who stayed`,
  churners: (n: number, share: number) => `${fmtInt(n)} churned (${fmtPct(share)})`,
  stayed: (n: number) => `${fmtInt(n)} stayed`,
  imbalance: (churned: number, rows: number, ratio: number, severity: string) =>
    `${fmtInt(churned)} churners among ${fmtInt(rows)} training rows: a ${fmtDec(ratio, 2)} : 1 ratio, rated ${severity}.`,
  strategy: (strategy: string) => `Strategy: ${words(strategy)}.`,
  tenure: 'Churn by tenure segment',
  tenureNote: (bucket: number, average: number | null) =>
    `Training split, ${bucket}-month segments${average === null ? '' : ` · dashed line: average ${fmtPct(average)}`}`,
  tenureLabel: (seg: { from: number; to: number } | null) => (seg ? `${seg.from} to ${seg.to} months` : 'tenure unknown'),
  tenureValue: (rate: number, churned: number, n: number) => `${fmtPct(rate)} · ${fmtInt(churned)} of ${fmtInt(n)}`,
  tenureTotal: (total: number, unknown: number | null) =>
    unknown ? `The segments and the ${fmtInt(unknown)} rows with no tenure add up to the ${fmtInt(total)} training rows.` : `The segments add up to ${fmtInt(total)} training rows.`,
  tenure0: (churned: number, n: number, rate: number, times: number | null, average: number | null) =>
    `Tenure 0 alone: ${fmtInt(churned)} of ${fmtInt(n)} churned (${fmtPct(rate)})${times === null ? '' : `, ${fmtDec(times, 1)} times the training average of ${fmtPct(average)}`}.`,

  // 3 decisions and features
  s3: {
    eyebrow: 'Decisions and features',
    title: (n: number) => `${word(n)} new signals, each with a business reason`,
    lead: 'The stage turns the test results into written decisions, then derives features that describe behaviour, not just raw counts. Everything is fitted on train and replayed on validation, test and every later scoring file.',
  },
  inputs: 'Model inputs',
  inputsNote: (raw: number, engineered: number, oneHot: number) => `${fmtInt(raw)} raw, ${fmtInt(engineered)} engineered, ${fmtInt(oneHot)} one-hot`,
  engineered: 'Engineered',
  engineeredNote: (families: number) => `in ${fmtInt(families)} families`,
  targetEncoded: 'Target encoded',
  decisions: 'Decisions logged',
  decisionsNote: 'each with rule and evidence',
  engineeredCaption: 'The engineered features with their tests on the training split',
  engCols: { feature: 'Engineered feature', family: 'Family', formula: 'Formula and business reason', d: "Cohen's d", signal: 'Signal' },
  constant: 'constant on train',
  notSignificant: (p: number | null) => `not significant (p ${fmtP(p)})`,
  honest: (constant: string[], notSignificant: { feature: string; band: string }[]) => {
    const parts = [
      ...(constant.length ? [`${list(constant)} never ${constant.length === 1 ? 'fires' : 'fire'} on the training data (constant)`] : []),
      ...notSignificant.map((f) => `${f.feature} has a ${f.band} d but is not significant`),
    ];
    if (!parts.length) return '';
    const n = constant.length + notSignificant.length;
    return `Honest notes: ${list(parts)}. ${n === 1 ? 'It stays' : n === 2 ? 'Both stay' : 'They stay'} in for parity with the first model version; the table says so instead of hiding it.`;
  },

  // 4 training
  s4: {
    eyebrow: 'Training', title: 'XGBoost, class weights and a chosen threshold',
    lead: (f: FitFacts, warned: boolean) =>
      `The stage runs in ${fmtDec(f.seconds, 1)} seconds: ${fmtInt(f.trees)} trees on ${fmtInt(f.trainRows)} rows. Train AUC is ${fmtDec(f.trainAuc, 4)} and validation AUC ${fmtDec(f.valAuc, 4)}; the gap of ${fmtDec(f.gap, 3)} ${warned ? 'is reported as a warning, not hidden' : 'stays under the warning limit'}.`,
  },
  trainAuc: 'Train AUC',
  trainAucNote: (rows: number | null) => `${fmtInt(rows)} training rows, the rows it learned from`,
  valAuc: 'Validation AUC',
  valAucNote: (n: number, churned: number) => `${fmtInt(n)} customers, ${fmtInt(churned)} churners`,
  gap: 'Train-val gap',
  gapNote: (limit: number | null) => (limit === null ? 'train AUC minus validation AUC' : `train AUC minus validation AUC, limit ${fmtDec(limit, 2)}`),
  paramsTitle: (source: string, version: string) => `XGBoost parameters · ${source} ${version}`,
  paramsNote: (source: string) =>
    source === 'frozen'
      ? 'Parameters are frozen for reproducibility. Ticking "Re-tune with Optuna" on the run page searches again.'
      : 'Parameters were searched with Optuna in this run.',
  mlflow: (runId: string, experiment: string) => `MLflow run ${runId} · experiment ${experiment}`,
  curveTitle: 'Choosing the threshold on validation',
  recallAt: (v: number) => `recall ${fmtDec(v, 3)}`,
  precisionAt: (v: number) => `precision ${fmtDec(v, 3)}`,
  thresholdMark: (v: number) => `threshold ${fmtDec(v, 4)}`,
  floorMark: (v: number) => `floor ${fmtDec(v, 4)}`,
  axis: 'x: decision threshold · y: share',
  curveSummary: (points: number, threshold: number, recall: number, precision: number, floor: number) =>
    `Precision and recall on validation for ${fmtInt(points)} thresholds. The chosen threshold ${fmtDec(threshold, 4)} gives recall ${fmtDec(recall, 3)} and precision ${fmtDec(precision, 3)}; the medium floor is ${fmtDec(floor, 4)}.`,
  curveNote: (method: string, criteria: Record<string, number>, points: number, floor: number, threshold: number) =>
    `Method ${method}: ${Object.entries(criteria).map(([k, v]) => `${words(k)} ${fmtDec(v, 2)}`).join(', ')}, searched over ${fmtInt(points)} thresholds. Customers between ${fmtDec(floor, 4)} and ${fmtDec(threshold, 4)} form the MEDIUM tier.`,
  shapTitle: 'What drives the score · mean |SHAP|',
  engineeredTag: 'engineered',
  shapAria: (bars: { feature: string; value: number }[]) => `Mean absolute SHAP value: ${bars.map((b) => `${b.feature} ${fmtDec(b.value, 3)}`).join(', ')}`,
  shapNote: (engineered: number, total: number, method: string, sample: number, seed: number) =>
    `${word(engineered)} of the ${lower(total)} strongest inputs are engineered features. ${method} on ${fmtInt(sample)} rows, seed ${seed}.`,

  // 5 gates, test set, registry
  s5: {
    eyebrow: 'Evaluation and registry',
    title: (gates: number, looks: number) => `${word(gates)} gates, ${looks === 1 ? 'one look' : `${lower(looks)} looks`} at the test set`,
    lead: 'A model reaches the registry only if it passes the gates on validation. Then the test set is opened once and whatever it says is recorded.',
  },
  gateName: (name: string) => ({ auc_roc: 'AUC', recall: 'Recall', precision: 'Precision' })[name] ?? words(name),
  gateNote: (limit: number) => `gate: at least ${fmtDec(limit, 2)}, on validation`,
  gateCount: (name: string, tp: number, churned: number, flagged: number, n: number) =>
    name === 'recall' ? `${fmtInt(tp)} of ${fmtInt(churned)} churners caught` : name === 'precision' ? `${fmtInt(tp)} of ${fmtInt(flagged)} flags right` : `${fmtInt(n)} customers, ${fmtInt(churned)} churners`,
  overfit: 'Overfit check',
  overfitNote: (limit: number) => `train-val AUC gap, limit ${fmtDec(limit, 2)}. A warning, not a gate.`,
  setsCaption: 'The four metric sets at the chosen threshold',
  setCols: { set: 'Set', rows: 'Rows', churned: 'Churned', auc: 'AUC', prAuc: 'PR-AUC', recall: 'Recall', precision: 'Precision', f1: 'F1', confusion: 'TP / FP / FN / TN', cost: 'Cost EUR' },
  setName: (key: string) => ({ val: 'validation', val_scoreable: 'validation, scoreable only', test: 'test, one look', test_scoreable: 'test, scoreable only' })[key] ?? key,
  boundsTitle: (met: boolean) => (met ? 'The test set repeated validation' : 'The test set did not repeat validation'),
  bounds: (b: Bound[]) =>
    `On the held-out test set ${b.map((x) => `${x.metric} is ${fmtDec(x.value, 3)} (${fmtInt(x.hits)} of ${fmtInt(x.of)} ${x.metric === 'recall' ? 'churners' : 'flags'}) against ${fmtDec(x.bound, 2)}`).join(' and ')}. The gate decision is made on validation, the test set is looked at once, and ${b.some((x) => !x.met) ? 'the shortfall is reported, not tuned away' : 'it held'}.`,
  scoreable: (rate0: number | null, auc: number, n: number, churned: number) =>
    `"Scoreable only" leaves out the customers the scoring stage never scores (no tenure or no order yet)${rate0 === null ? '' : `; those with zero tenure churn at ${fmtPct(rate0)} in training`}. It is the honest preview of live performance: AUC ${fmtDec(auc, 3)} on ${fmtInt(n)} customers with ${fmtInt(churned)} churners.`,
  worthTitle: 'What the model is worth on test',
  withModel: 'With the model',
  nobody: 'Flagging nobody',
  reduction: 'Reduction',
  assumption: (fn: number, fp: number) => `Assumption: a missed churner costs ${fmtEur(fn)}, a wasted call ${fmtEur(fp)}.`,
  scoreableCost: (c: CostFacts) => `Scoreable only: ${fmtEur(c.model)} against ${fmtEur(c.nobody)} for flagging nobody, ${fmtPct(c.reduction)} less.`,
  golden: (status: string | null, compared: number | null, path: string | null, version: string) =>
    status === 'match'
      ? `Golden check: ${fmtInt(compared)} metrics equal ${path ?? 'the golden file'}.`
      : status === 'no_golden'
        ? `Golden check: no golden file for ${version} yet (${path ?? 'none'}), so there was nothing to compare.`
        : `Golden check: ${status ?? 'not run'}.`,
  goldenReproduced: (g: { status: string | null; compared: number | null; passed: number | null; failed: number | null; runId: string | null; byProject: boolean }, version: string) => {
    const who = `${g.byProject ? 'Run project' : 'Training run'} ${g.runId ?? ''}`;
    const before = 'the production run came before the golden file was pinned.';
    return g.status === 'match' && !g.failed
      ? `Golden check: ${who} re-trained ${version} and matched all ${fmtInt(g.compared)} pinned golden values exactly; ${before}`
      : `Golden check: ${who} re-trained ${version}: ${fmtInt(g.passed)} of ${fmtInt(g.compared)} pinned golden values matched, ${fmtInt(g.failed)} did not (${g.status ?? 'not run'}); ${before}`;
  },
  goldenWord: (status: string | null) => (status === 'match' ? 'MATCH' : status === 'no_golden' ? 'NO GOLDEN' : (status ?? 'NONE').toUpperCase()),
  registry: (version: string, registered: string, now: string, promotedAt: string | null) =>
    registered === now || !registered
      ? `Registered as ${version}, stage ${now}.`
      : `Registered as ${version} in ${registered}; in ${now} now${promotedAt ? ` (promoted ${fmtTs(promotedAt)})` : ''}.`,
};
