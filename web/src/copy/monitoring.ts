import { fmtDec, fmtEur, fmtInt, fmtPct, fmtTs } from '../model/format';

const plural = (n: number, word: string, many = `${word}s`) => `${fmtInt(n)} ${n === 1 ? word : many}`;
const sentence = (s: string) => (s ? s[0].toUpperCase() + s.slice(1) : s);
const list = (items: string[]) => (items.length < 2 ? items.join('') : `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`);

export const monitoringCopy = {
  eyebrow: (runId: string, asOf: string) => `ML engineer · monitoring run ${runId} · as of ${asOf} (simulated month)`,
  eyebrowPlain: 'ML engineer · monitoring',
  title: 'Is the model still looking at the world it was trained on?',
  lead: 'Every scoring run compares the new file with the training reference, checks the file contract, watches the score distribution, and grades older predictions once their outcomes arrive.',
  empty: 'No scoring run yet. Start one from Pipeline run.',

  banner: {
    label: 'Alerts of this run',
    meta: (rule: string, alerts: number, exit: number | null) => `rule ${rule} · ${plural(alerts, 'alert')}${exit === null ? '' : ` · run exit code ${exit}`}`,
    metaNone: (exit: number | null) => `no alerts${exit === null ? '' : ` · run exit code ${exit}`}`,
    drift: (feature: string, psi: number, band: string, bandValue: number) => `${feature} has drifted: PSI ${fmtDec(psi, 3)}, above the ${band} band of ${fmtDec(bandValue, 2)}.`,
    other: (text: string) => `${sentence(text)}.`,
    none: 'No alerts: every input, the file contract and the scores stayed inside their bands.',
    more: 'Also raised in this run:',
    steadyLead: 'Expected in this simulation:',
    steady: (feature: string, quiet: number, others: number) =>
      `the same customers age one month per file, so ${feature} moves away from the training data while ${quiet === others ? `the other ${plural(others, 'input')}` : `${fmtInt(quiet)} of the other ${plural(others, 'input')}`} stay below the warning band.`,
    steadyMore: 'More on this scenario and the flagged-share reference',
    steadyNote: (note: string) => `${sentence(note)}.`,
    quiet: (count: number, max: number | null) =>
      max === null ? '' : `The other ${plural(count, 'input')} stay below the warning band; the highest of them is ${fmtDec(max, 3)}.`,
    critical: 'Critical',
    warning: 'Warning',
    ofInputs: (n: number) => `of ${plural(n, 'input')}`,
  },

  psi: {
    eyebrow: 'Data drift · PSI per input, this run against training',
    warning: (v: number) => `warning ${fmtDec(v, 2)}`,
    critical: (v: number) => `critical ${fmtDec(v, 2)}`,
    scale: (max: number) => `scale 0 to ${fmtDec(max, 2)}`,
    rows: (min: number, max: number) => (min === max ? `measured on ${fmtInt(min)} rows per input` : `measured on ${fmtInt(min)} to ${fmtInt(max)} non-missing rows per input`),
    rowTitle: (feature: string, kind: string, n: number) => `${feature} (${kind}), ${fmtInt(n)} rows`,
  },

  history: {
    eyebrow: (n: number) => `Highest PSI per run · ${plural(n, 'scoring run')}`,
    summary: (points: { date: string; psi: number }[]) => `Highest PSI per scoring run: ${points.map((p) => `${p.date} ${fmtDec(p.psi, 3)}`).join(', ')}.`,
    line: 'highest PSI',
    alerts: (alerts: number[]) => `Alerts per run: ${alerts.join(', ')}.`,
    crossing: (date: string, feature: string | null, staysAbove: boolean) =>
      `${feature ?? 'An input'} crossed the critical band on ${date}${staysAbove ? ' and has stayed above it since' : ''}.`,
    noCrossing: 'No run has crossed the critical band.',
    switches: 'A dotted line marks the first run under a newly registered version label.',
    sameFile: (versions: string[]) => `${list(versions)} re-registered the same model file (same sha256) with corrected reference metrics.`,
    table: 'The runs as a table',
    caption: 'Highest PSI per scoring run',
    columns: { date: 'Scored on', model: 'Model', psi: 'Highest PSI', feature: 'Input', alerts: 'Alerts' },
  },

  prediction: {
    eyebrow: 'Prediction drift',
    scorePsi: 'Score PSI',
    scoreNote: (psi: number | null, warning: number) => (psi === null ? '' : psi < warning ? `inside the warning band of ${fmtDec(warning, 2)}` : `above the warning band of ${fmtDec(warning, 2)}`),
    flagged: 'Flagged share',
    flaggedNote: (reference: number | null, ratio: number | null) => `reference ${fmtPct(reference, 2)}${ratio === null ? '' : `, ratio ${fmtDec(ratio, 2)}`}`,
    mean: 'Mean probability',
    meanNote: (scored: number | null) => (scored === null ? '' : `over ${fmtInt(scored)} scored customers`),
    verdict: (held: boolean) =>
      held ? 'The inputs moved, but the score distribution held: the score PSI is inside its band.' : 'The score distribution moved: the score PSI is above its warning band.',
  },

  schema: {
    title: 'Schema drift and the file contract',
    lead: 'Before anything is scored, each file is checked against the contract: added or missing columns, unseen categories and missing values, each against the training reference.',
    caption: 'Schema checks of this run',
    columns: { subject: 'Subject', metric: 'Metric', value: 'Value', reference: 'Reference', status: 'Status' },
    band: (v: number) => `warning from ${fmtPct(v, 0)}`,
    group: (n: number) => `${fmtInt(n)} categorical columns`,
  },

  quarantine: {
    eyebrow: 'Quarantine · rows refused by the contract',
    of: (received: number) => `of ${fmtInt(received)} rows, never loaded, never scored`,
    share: (share: number | null, warning: number) => `${fmtPct(share, 2)} of the file · warning from ${fmtPct(warning, 0)}`,
    row: (row: number, customer: string) => `row ${fmtInt(row)} · ${customer}`,
    check: (column: string, value: string, check: string) =>
      check === 'range' ? `${column} = ${value}, out of range` : `${column} = ${value}, failed ${check.replaceAll('_', ' ')}`,
    more: (n: number) => `${plural(n, 'more row')} in quarantine_rows`,
    note: 'Each refused row is stored with the checks it failed, so the source system can be fixed.',
    none: 'No row was refused: every row met the contract.',
  },

  cohorts: {
    title: 'Graded on outcomes, once they arrive',
    lead: (drop: number) =>
      `When an outcome file arrives (simulated here, like the monthly customer files), each older scoring run is graded on what its customers did. The white tick is the level that cohort's own model reached on its scoreable test set; the dashed tick sits ${fmtDec(drop, 2)} below it, and a cohort that falls under it raises a warning.`,
    verdict: (warned: string[], total: number) =>
      warned.length ? `${plural(warned.length, 'cohort')} of ${fmtInt(total)} fell below the warning line: ${list(warned)}.` : `None of the ${plural(total, 'cohort')} has fallen below its warning line.`,
    waiting: (dates: string[]) => (dates.length ? `Still waiting for labels: the run of ${list(dates)}.` : ''),
    minChurners: (n: number) => `A grade needs at least ${plural(n, 'churner')} in the cohort.`,
    caption: 'Graded cohorts with the reference of the model that scored them',
    columns: { date: 'Scored on', model: 'Model', labelled: 'Labelled', churned: 'Churned', confusion: 'TP / FP / FN / TN', recall: 'Recall', precision: 'Precision', cost: 'Cost EUR', status: 'Status' },
    newModel: (model: string) => `new version ${model}`,
    bar: (metric: string, value: number | null, ref: number | null, warn: number | null) =>
      `${metric} ${fmtDec(value, 3)}, reference ${fmtDec(ref, 3)}, warning below ${fmtDec(warn, 3)}`,
    statusTitle: (recall: string, precision: string) => `recall ${recall}, precision ${precision}`,
    refsTitle: 'The references: the scoreable test set of each model',
    ref: (r: { model: string | null; recall: number | null; precision: number | null; n: number | null; churners: number | null; flagged: number | null; caught: number | null }) =>
      r.n === null || r.caught === null
        ? `recall ${fmtDec(r.recall, 3)}, precision ${fmtDec(r.precision, 3)}`
        : `recall ${fmtDec(r.recall, 3)} (${fmtInt(r.caught)} of ${fmtInt(r.churners)} churners), precision ${fmtDec(r.precision, 3)} (${fmtInt(r.caught)} of ${fmtInt(r.flagged)} flags), ${fmtInt(r.n)} customers`,
    production: 'production, grades its first cohort next',
    /** why a version's reference differs from the one before it (release history; no numbers) */
    refWhy: {
      'v3.0.1': 'switched the reference to the production scoreable rule: only the customers stage 6 actually scores',
      'v3.0.2': 'rebuilt the monitoring references from the population a live file can hold',
    } as Record<string, string>,
    latest: 'Latest graded cohort',
    latestOf: (date: string | null, model: string | null) => `scored on ${date ?? '\u2014'}${model ? ` by ${model}` : ''}`,
    auc: 'AUC',
    aucNote: (n: number | null) => (n === null ? '' : `${fmtInt(n)} customers graded`),
    brier: 'Brier score',
    brierNote: 'mean squared error of the probability',
    loaded: 'Outcomes loaded',
    loadedNote: (linked: number | null, unlinked: number | null) => `${fmtInt(linked)} linked to a prediction, ${fmtInt(unlinked)} not`,
    deactivated: 'Deactivated',
    deactivatedNote: 'customers the labels run marked inactive',
    empty: 'Waiting for labels: a cohort is graded once its outcome window has closed.',
    cost: (eur: number) => fmtEur(eur),
  },

  registry: {
    title: 'Registry and run heartbeat',
    eyebrow: 'Registry',
    promoted: 'promoted',
    thresholds: 'threshold / medium floor',
    rows: 'rows train / val / test',
    sha: 'model.ubj sha256',
    mlflow: 'MLflow run',
    trainedBy: 'trained by run',
    versions: 'Versions',
    registered: (ts: string) => `registered ${fmtTs(ts)}`,
    archived: (ts: string) => `archived ${fmtTs(ts)}`,
    events: 'Registry events',
    event: (message: string) => message.replaceAll('->', '\u2192'),
    empty: 'No production model. Promote one: make promote VERSION=<version>.',
  },

  heartbeat: {
    eyebrow: (n: number) => `Run heartbeat · last ${plural(n, 'run')}`,
    completed: 'Completed',
    failed: 'Failed',
    last: 'Last finished',
    levels: 'Highest stage level',
    strip: (beats: { type: string; level: string; date: string }[]) => `Runs from oldest to newest: ${beats.map((b) => `${b.date} ${b.type} ${b.level}`).join(', ')}.`,
    cell: (type: string, runId: string, level: string) => `${type} ${runId}: ${level}`,
    letters: { training: 'T', scoring: 'S', labels: 'L' } as Record<string, string>,
    legend: 'T training · S scoring · L labels · oldest left, newest right',
    caption: 'The last runs, newest first',
    columns: { type: 'Type', run: 'Run', level: 'Level', took: 'Took', what: 'What happened' },
    took: (s: number | null) => (s === null ? '\u2014' : s < 1 ? '<1 s' : `${fmtInt(s)} s`),
    scoring: (received: number | null, scored: number | null, alerts: number | null) =>
      `${fmtInt(received)} received, ${fmtInt(scored)} scored, ${plural(alerts ?? 0, 'alert')}`,
    labels: (outcomes: number | null) => `${fmtInt(outcomes)} outcomes loaded`,
    training: 'training, stages 0 to 5',
    failedRun: 'failed',
  },
};
