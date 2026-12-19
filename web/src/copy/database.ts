import { fmtInt } from '../model/format';

const WORDS = ['No', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine', 'Ten', 'Eleven', 'Twelve'];
const word = (n: number) => WORDS[n] ?? fmtInt(n);
const plural = (n: number, one: string, many = `${one}s`) => `${fmtInt(n)} ${n === 1 ? one : many}`;
const list = (items: string[]) => (items.length < 2 ? items.join('') : `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`);

export const databaseCopy = {
  eyebrow: (live: boolean) => (live ? 'Database · PostgreSQL · read role' : 'Database · PostgreSQL schema · snapshot'),
  title: (tables: number, views: number) => `${word(tables)} tables, ${word(views).toLowerCase()} views, one colour each.`,
  lead: 'Pick a table to see every column and how it connects. A foreign key always wears the colour of the table it points to, so you can follow a prediction back to its run, its model and its customer by colour alone.',
  legendPk: 'primary key: identifies the row',
  legendFk: 'foreign key, in the colour of the table it points to',
  tablesLabel: 'The tables',

  purpose: {
    training_rows: 'The de-duplicated rows the model learns from, with the split assigned by stage 1.',
    feature_stats: 'One row per feature: the statistical test, the effect size and the decision taken.',
    model_versions: 'The model registry: stage, thresholds, metrics, gate results and file hashes.',
    batch_runs: 'One row per run: type, status, row counts, tier counts, alerts and duration.',
    pipeline_events: 'The glass-box log: every stage start, step and end of every run.',
    customers: 'The latest known state of each customer, updated by every scoring file.',
    quarantine_rows: 'Rows the file contract refused, stored with the checks they failed.',
    predictions: 'Every score ever made, with its tier, three reasons and the thresholds used.',
    customer_outcomes: 'What really happened to each customer in the outcome window after a score.',
    monitor_results: 'One row per monitored number: drift, schema checks and graded performance.',
    v_customer_ml_features: 'The scorer contract: one flat row per active customer.',
    v_customer_latest_risk: 'The latest prediction, tier and reasons per active customer.',
    v_top_at_risk: 'The highest-risk HIGH and MEDIUM customers, ranked: the call list.',
    v_churn_trend: 'Tier counts, share HIGH and drift per scoring run.',
    v_cohort_performance: 'Recall, precision and cost per scored cohort with outcomes.',
    v_prediction_lineage: 'From a prediction back to its run, source file, model and git commit.',
  } as Record<string, string>,

  cols: (n: number) => `${fmtInt(n)} cols`,
  rows: (n: number) => plural(n, 'row'),
  insertOnly: 'insert-only',
  insertOnlyTitle: 'A trigger refuses UPDATE and DELETE on this table',
  writtenBy: (stages: number[], runner: string | null = null) => {
    const named = stages.length ? `stage${stages.length === 1 ? '' : 's'} ${list(stages.map(String))}` : '';
    if (runner === 'opens_every_run') return named ? `opened by every run, updated by ${named}` : 'opened by every run';
    if (runner === 'logs_every_stage') return 'written by every stage (run log)';
    return named ? `written by ${named}` : 'written by no stage';
  },
  enumType: (name: string) => `${name} (enum)`,
  enumTitle: (name: string, labels: string[]) => `enum ${name}: ${labels.join(', ')}`,
  pk: 'PK',
  fk: 'FK',
  fkChip: (column: string, table: string) => `${column} \u2192 ${table}`,
  fkTitle: (column: string, table: string, ref: string) => `${column} points to ${table}.${ref}`,
  open: (name: string) => `Show the columns of ${name}`,

  detailMeta: (written: string, columns: number, fks: number, rows: number) => `${written} · ${plural(columns, 'column')} · ${plural(fks, 'foreign-key column')} · ${plural(rows, 'row')}`,
  viewMeta: (columns: number, rows: number) => `view · ${plural(columns, 'column')} · ${plural(rows, 'row')}`,
  referencedBy: 'Referenced by',
  noTable: 'no table',
  readBy: 'Read by views',
  none: 'none',
  reads: 'Reads',
  columnsLabel: (name: string) => `Columns of ${name}`,
  columnRef: (table: string, column: string) => `\u2192 ${table}.${column}`,
  unknown: (name: string) => `There is no table or view called ${name}. Pick one of the cards.`,

  viewsTitle: (n: number) => `${word(n)} views: the questions the console asks`,
  viewsLead: 'Each view answers one question the console asks. A view is a dashed card listing the tables it reads.',

  rowsTitle: (name: string) => `Rows of ${name}`,
  limit: 'Row limit',
  run: 'Run',
  allRuns: 'All runs',
  noRunColumn: 'no run column to filter on',
  showing: (shown: number, total: number) => `${fmtInt(shown)} of ${plural(total, 'row')}`,
  noRows: 'No rows match.',
  rowsCaption: (name: string) => `Rows of ${name}`,
  snapshotCount: (n: number, name: string) => `${plural(n, 'row')} in ${name} when the snapshot was taken.`,
  snapshotNote: 'Rows are available in live mode.',

  lineageTitle: 'Prediction lineage',
  lineageLead: 'Follow one prediction back to its run, its source file, its model and the git commit that scored it.',
  lineageLabel: 'Prediction id',
  lookup: 'Look up',
  looking: 'Looking up',
  invalid: 'Type a prediction id: a whole number above 0.',
  notFound: (id: number) => `No prediction has the id ${id}.`,
  notExported: (id: number, n: number) => `Prediction ${id} is not in this snapshot. The snapshot holds the lineage of the call list's top ${fmtInt(n)}; pick one below.`,
  exported: 'Exported ids',
  groups: { predictions: 'Prediction', batch_runs: 'Scoring run', model_versions: 'Model', customer_outcomes: 'Outcome', other: 'Other' } as Record<string, string>,
  resultTitle: (id: number) => `Lineage of prediction ${id}`,
};
