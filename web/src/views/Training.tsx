/** Training.dc.html: the production model's training run in five numbered sections (stages 1 to 5). Bodies:
 * /api/training, /api/eda, /api/model (and /api/runs for the newest Run project's id). */
import { useId } from 'react';
import { useClient } from '../app/ConsoleContext';
import { useResource, type Resource } from '../app/useResource';
import { BarRow } from '../components/BarRow';
import { Card, Grid, Stat } from '../components/Card';
import { Chip } from '../components/Chip';
import { DataTable } from '../components/DataTable';
import { Section } from '../components/Section';
import { Loaded, MissingFiles } from '../components/States';
import { trainingCopy as c } from '../copy/training';
import type { EdaBody, ModelBody, TrainingBody } from '../api/types';
import { fmtDec, fmtInt, fmtP, fmtPct, fmtSigned } from '../model/format';
import {
  categoricalTests, cleaningSteps, dropSummary, effectScale, engineeredRows, families, goldenFacts, leakFacts, numericTests, shortRun, splitRows,
  targetEncoded, tenureRows, timesAverage, type CategoricalTest, type NumericTest,
} from '../model/training';
import { Gates, Fit } from './TrainingModel';
import { EffectBar, Numbered, SIGNAL_TONE } from './TrainingParts';
import css from './Training.module.css';

export interface TrainingData { t: TrainingBody; eda: EdaBody | null; model: ModelBody | null; project: string | null }

// ---------------------------------------------------------------- 1 cleaning

function LeakBar({ kept, raw, removed }: { kept: number; raw: number; removed: number }) {
  const id = useId();
  return (
    <div className={css.leakBar} role="img" aria-label={c.leakAria(kept, raw, removed)}>
      <span className={css.leakKept} style={{ width: `${(kept / raw) * 100}%` }} />
      <svg className={css.leakRemoved} aria-hidden="true">
        <defs>
          <pattern id={`${id}s`} width="12" height="12" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="12" height="12" className={css.stripeBack} />
            <rect width="6" height="12" className={css.stripe} />
          </pattern>
        </defs>
        <rect width="100%" height="100%" fill={`url(#${id}s)`} />
      </svg>
    </div>
  );
}

function SplitTable({ t }: { t: TrainingBody }) {
  return (
    <>
      <DataTable caption={c.splitsCaption} minWidth={480}
        columns={[
          { key: 'split', label: c.splitCols.split }, { key: 'rows', label: c.splitCols.rows, align: 'right' },
          { key: 'churned', label: c.splitCols.churned, align: 'right' }, { key: 'rate', label: c.splitCols.rate, align: 'right' },
          { key: 'tenure0', label: c.splitCols.tenure0, align: 'right' }, { key: 'scoreable', label: c.splitCols.scoreable, align: 'right' },
        ]}
        rows={splitRows(t).map((r) => ({
          split: c.splitName(r.split), rows: <span className="mono">{fmtInt(r.rows)}</span>, churned: <span className="mono">{fmtInt(r.churned)}</span>,
          rate: <span className="mono">{fmtPct(r.churnRate)}</span>, tenure0: <span className="mono">{fmtInt(r.tenure0)}</span>,
          scoreable: <span className="mono">{fmtInt(r.scoreable)}</span>,
        }))} />
      <p className={css.note}>{c.splitNote}</p>
    </>
  );
}

function Cleaning({ t }: { t: TrainingBody }) {
  const f = leakFacts(t);
  const steps = cleaningSteps(t);
  const level = t.cleaning.level;
  return (
    <Numbered n={1} eyebrow={c.s1.eyebrow} title={c.s1.title} lead={c.s1.lead}>
      <div className={css.two}>
        <div className={`${css.colA} ${css.column}`}>
          <Card className={css.cardStack}>
            <div className={css.stats3}>
              <Stat label={c.rowsRead} value={fmtInt(f.rowsRead)} />
              <Stat label={c.copiesRemoved} value={fmtInt(f.copiesRemoved)} tone="coral" />
              <Stat label={c.customersKept} value={fmtInt(f.customersKept)} tone="teal" />
            </div>
            <LeakBar kept={f.customersKept} raw={f.rowsRead} removed={f.copiesRemoved} />
            <p className={css.body14}>{c.families(f)}</p>
            <p className={css.chipLine}>{level && <Chip word={level} />}<span>{c.levelNote(level)}</span></p>
          </Card>
          <SplitTable t={t} />
        </div>
        <div className={`${css.colB} ${css.column}`}>
          <DataTable caption={c.stepsCaption} minWidth={560}
            columns={[
              { key: 'step', label: c.stepCols.step, width: '22%' }, { key: 'column', label: c.stepCols.column, width: '30%' },
              { key: 'rule', label: c.stepCols.rule, width: '30%' }, { key: 'rows', label: c.stepCols.rows, align: 'right', width: '18%' },
            ]}
            rows={steps.rows.map((r) => ({
              step: <span className={`mono ${r.key ? css.coral : ''}`}>{r.step}</span>,
              column: <span className={`mono ${css.muted}`}>{r.step === 'clip' ? c.clipColumn(steps.clipColumns) : r.column}</span>,
              rule: r.step === 'clip' ? c.clipRule : r.rule,
              rows: <span className={`mono ${r.key ? css.coral : ''}`}>{fmtInt(r.rows)}</span>,
            }))} />
        </div>
      </div>
    </Numbered>
  );
}

// ---------------------------------------------------------------- 2 exploration

function NumericTable({ rows }: { rows: NumericTest[] }) {
  const scale = effectScale(rows.map((r) => r.d));
  return (
    <DataTable caption={c.numericCaption} minWidth={860}
      columns={[
        { key: 'feature', label: c.numCols.feature, width: '27%' }, { key: 'p', label: c.numCols.p, align: 'right', width: '11%' },
        { key: 'd', label: c.numCols.d, width: '24%' }, { key: 'band', label: c.numCols.band, width: '12%' },
        { key: 'skew', label: c.numCols.skew, align: 'right', width: '10%' }, { key: 'transform', label: c.numCols.transform, width: '16%' },
      ]}
      rows={rows.map((r) => ({
        feature: <span className="mono">{r.feature}{r.dropCandidate && <span className={css.tag}>{c.dropMark}</span>}</span>,
        p: <span className={`mono ${r.dropCandidate ? css.dim : ''}`}>{fmtP(r.p)}</span>,
        d: <EffectBar value={r.d} scale={scale} band={r.band} text={fmtSigned(r.d, 2)} />,
        band: <span className={r.band === 'negligible' ? css.dim : ''}>{r.band}</span>,
        skew: <span className="mono">{fmtDec(r.skewness, 2)}</span>,
        transform: <span className={css.muted}>{r.transform}</span>,
      }))} />
  );
}

function CategoricalTable({ rows, rule }: { rows: CategoricalTest[]; rule: number }) {
  const scale = effectScale(rows.map((r) => r.v), rule);
  return (
    <div className={css.column}>
      <DataTable caption={c.categoricalCaption} minWidth={560}
        columns={[
          { key: 'feature', label: c.catCols.feature, width: '30%' }, { key: 'p', label: c.catCols.p, align: 'right', width: '14%' },
          { key: 'v', label: c.catCols.v, width: '32%' }, { key: 'decision', label: c.catCols.decision, width: '24%' },
        ]}
        rows={rows.map((r) => ({
          feature: <span className="mono">{r.feature}</span>,
          p: <span className={`mono ${r.dropCandidate ? css.dim : ''}`}>{fmtP(r.p)}</span>,
          v: <EffectBar value={r.v} scale={scale} band={r.band} text={fmtDec(r.v, 3)} rule={{ at: rule, label: c.ruleMark(rule) }} />,
          decision: <span className={r.decision === 'target_encode' ? css.decisionKey : css.muted}>{c.decision(r.decision)}</span>,
        }))} />
      <p className={css.note}><span className={css.ruleKey} aria-hidden="true" />{c.ruleLegend(rule)}</p>
    </div>
  );
}

function Lead({ parts }: { parts: readonly [string, string] }) {
  return <p className={css.say}><strong className={css.white}>{parts[0]}</strong>{parts[1]}</p>;
}

function TestsSay({ t, numeric, categorical, rule }: { t: TrainingBody; numeric: NumericTest[]; categorical: CategoricalTest[]; rule: number }) {
  const d = dropSummary(t);
  const ruleText = t.eda.drop_candidates.find((r) => r.kind === 'numeric')?.rule;
  return (
    <Card className={css.cardStack}>
      <div className={css.cardTitle}>{c.testsSay}</div>
      {numeric[0] && <Lead parts={c.dominates(numeric[0], numeric.filter((r) => r.band === 'large').length)} />}
      <Lead parts={c.encodingRule(rule, categorical.filter((r) => r.passesRule).length, categorical.length)} />
      <p className={css.body14}>{c.drops(d)}</p>
      <ul className={css.names} aria-label={c.dropMark}>
        {[...d.numeric, ...d.categorical].map((f) => <li key={f}>{f}</li>)}
      </ul>
      {ruleText && <p className={css.monoNote}>{c.dropRule(String(ruleText))}</p>}
      <p className={css.note}>{c.vif(d)}</p>
    </Card>
  );
}

function Balance({ t }: { t: TrainingBody }) {
  const b = t.eda.class_balance;
  if (!b) return null;
  const share = b.churned / b.rows;
  return (
    <Card className={css.cardStack}>
      <div className={css.cardTitle}>{c.balance}</div>
      <div className={css.balanceBar} role="img" aria-label={c.balanceAria(b.churned, b.rows)}>
        <span className={css.balanceChurned} style={{ width: `${share * 100}%` }} />
        <span className={css.balanceStayed} />
      </div>
      <div className={css.legend}>
        <span className={css.coral}>{c.churners(b.churned, share)}</span>
        <span className={css.muted}>{c.stayed(b.rows - b.churned)}</span>
      </div>
      <p className={css.say}>{c.imbalance(b.churned, b.rows, b.imbalance_ratio, b.severity)}</p>
      <p className={css.body14}>{c.strategy(b.strategy)}</p>
      <p className={css.monoNote}>{b.rationale}</p>
    </Card>
  );
}

function Tenure({ eda }: { eda: EdaBody }) {
  const { rows, total } = tenureRows(eda);
  const max = Math.max(...rows.map((r) => r.rate)) * 1.08 || 1;
  const avg = eda.churn_rate;
  const unknown = eda.tenure_unknown?.n ?? null;
  return (
    <Card className={css.cardStack}>
      <div className={css.cardHead}>
        <span className={css.cardTitle}>{c.tenure}</span>
        <span className={css.monoNote}>{c.tenureNote(eda.tenure_bucket, avg)}</span>
      </div>
      <div className={css.bars}>
        {rows.map((r) => (
          <BarRow key={r.label ? r.label.from : 'unknown'} label={c.tenureLabel(r.label)} value={r.rate} max={max} text={c.tenureValue(r.rate, r.churned, r.n)}
            tone={r.label === null ? 'ice' : avg !== null && r.rate > avg ? 'coral' : 'teal'}
            marks={avg === null ? [] : [{ at: avg, label: fmtPct(avg) }]} valueWidth="19ch" />
        ))}
      </div>
      <p className={css.note}>{c.tenureTotal(total, unknown)}</p>
      {eda.tenure0.rate !== null && (
        <p className={css.body14}>{c.tenure0(eda.tenure0.churned, eda.tenure0.n, eda.tenure0.rate, timesAverage(eda.tenure0.rate, avg), avg)}</p>
      )}
    </Card>
  );
}

function Exploration({ t, eda }: { t: TrainingBody; eda: EdaBody | null }) {
  const numeric = numericTests(t);
  const rule = eda?.cramers_v_rule ?? 0;
  const categorical = categoricalTests(t, rule);
  return (
    <Numbered n={2} eyebrow={c.s2.eyebrow} title={c.s2.title} lead={c.s2.lead(Number(t.eda.metrics.rows ?? 0))}>
      <NumericTable rows={numeric} />
      <div className={css.two}>
        <div className={css.colWide}><CategoricalTable rows={categorical} rule={rule} /></div>
        <div className={css.colNarrow}><TestsSay t={t} numeric={numeric} categorical={categorical} rule={rule} /></div>
      </div>
      <div className={css.two}>
        <div className={css.colWide}>{eda && <Tenure eda={eda} />}</div>
        <div className={css.colNarrow}><Balance t={t} /></div>
      </div>
    </Numbered>
  );
}

// ---------------------------------------------------------------- 3 decisions and features

function Features({ t }: { t: TrainingBody }) {
  const rows = engineeredRows(t);
  const g = t.features.groups;
  const encoded = targetEncoded(t);
  const constant = rows.filter((r) => r.constant).map((r) => r.feature);
  const notSig = rows.filter((r) => r.notSignificant).map((r) => ({ feature: r.feature, band: r.band }));
  const honest = c.honest(constant, notSig);
  return (
    <Numbered n={3} eyebrow={c.s3.eyebrow} title={c.s3.title(rows.length)} lead={c.s3.lead}>
      <Grid min={200}>
        <Card className={css.tile}><Stat label={c.inputs} value={fmtInt(g.inputs)} note={c.inputsNote(g.raw, g.engineered, g.one_hot)} /></Card>
        <Card className={css.tile}><Stat label={c.engineered} value={fmtInt(g.engineered)} note={c.engineeredNote(families(rows).length)} tone="amber" /></Card>
        <Card className={css.tile}><Stat label={c.targetEncoded} value={fmtInt(g.target_encoded)} note={encoded.join(', ')} /></Card>
        <Card className={css.tile}><Stat label={c.decisions} value={fmtInt(t.features.decisions.length)} note={c.decisionsNote} /></Card>
      </Grid>
      <DataTable caption={c.engineeredCaption} minWidth={940}
        columns={[
          { key: 'feature', label: c.engCols.feature, width: '25%' }, { key: 'family', label: c.engCols.family, width: '13%' },
          { key: 'formula', label: c.engCols.formula, width: '38%' }, { key: 'd', label: c.engCols.d, align: 'right', width: '9%' },
          { key: 'signal', label: c.engCols.signal, width: '15%' },
        ]}
        rows={rows.map((r) => ({
          feature: <span className="mono">{r.feature}</span>,
          family: <span className={css.muted}>{r.family}</span>,
          formula: <span className={css.formula}><span>{r.formula}</span><span className={css.reason}>{r.reason}</span></span>,
          d: <span className="mono">{fmtSigned(r.d, 2)}</span>,
          signal: (
            <span className={css.signal}>
              {/* a d that looks like an effect but fails the test reads "not significant", never "negligible" */}
              {r.notSignificant
                ? <span className={css['s-dim']} data-testid="not-significant">{c.notSignificant(r.p)}</span>
                : <span className={css[`s-${SIGNAL_TONE[r.signal] ?? 'dim'}`]}>{r.signal}</span>}
              {r.constant && <span className={css.flag}>{c.constant}</span>}
            </span>
          ),
        }))} />
      {honest && <p className={css.note}>{honest}</p>}
    </Numbered>
  );
}

// ---------------------------------------------------------------- page

/** The pinned golden values the newest Run project matched when it re-trained the production version, if it did. */
function reproducedCount(t: TrainingBody, project: string | null): number | null {
  const g = goldenFacts(t, project);
  return g.kind === 'reproduced' && g.byProject && g.status === 'match' && !g.failed ? g.compared : null;
}

function Page({ data }: { data: TrainingData }) {
  const { t } = data;
  return (
    <>
      <Section level={1} eyebrow={c.eyebrow(t.run_id)} title={c.title} lead={c.lead}>
        <p className={css.source}>
          {t.source === 'production' ? c.source(t.model_version ?? '', shortRun(t.run_id), data.project && shortRun(data.project), reproducedCount(t, data.project)) : c.sourceLatest(shortRun(t.run_id))}
        </p>
        <MissingFiles paths={t.missing} />
      </Section>
      <Cleaning t={t} />
      <Exploration t={t} eda={data.eda} />
      <Features t={t} />
      <Fit t={t} model={data.model} />
      <Gates t={t} eda={data.eda} model={data.model} project={data.project} />
    </>
  );
}

/** One resource from the page's bodies: loading until all three answered, an error (retry loads all again) if any
 * failed. The runs body only adds the Run project's id, so its failure does not block the page. */
function useTrainingData(): Resource<TrainingData | null> & { retry: () => void } {
  const client = useClient();
  const t = useResource(() => client.training(), [client]);
  const eda = useResource(() => client.eda(), [client]);
  const model = useResource(() => client.model(), [client]);
  const runs = useResource(() => client.runs(), [client]);
  const parts = [t, eda, model];
  const retry = () => parts.forEach((p) => p.retry());
  const failed = parts.find((p) => p.status === 'error');
  if (failed?.status === 'error') return { status: 'error', data: null, error: failed.error, retry };
  if (t.status !== 'ready' || eda.status !== 'ready' || model.status !== 'ready' || runs.status === 'loading') return { status: 'loading', data: null, error: null, retry };
  const project = runs.status === 'ready' ? runs.data.latest_project : null;
  return { status: 'ready', data: t.data ? { t: t.data, eda: eda.data, model: model.data, project } : null, error: null, retry };
}

export function Training() {
  const res = useTrainingData();
  return <Loaded res={res} empty={c.empty}>{(data) => <Page data={data} />}</Loaded>;
}
