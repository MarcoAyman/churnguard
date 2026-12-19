/** Training story sections 4 (XGBoost, threshold curve, SHAP) and 5 (gates, the test set, cost, golden check,
 * registry). */
import { Card, Grid, Stat } from '../components/Card';
import { Chip } from '../components/Chip';
import { DataTable } from '../components/DataTable';
import { LineChart } from '../components/LineChart';
import { trainingCopy as c } from '../copy/training';
import type { EdaBody, ModelBody, TrainingBody } from '../api/types';
import { fmtDec, fmtEur, fmtInt, fmtPct } from '../model/format';
import {
  costFacts, curveFacts, fitFacts, fmtParam, gateCards, goldenFacts, metricSets, overfitWarnings, params, registryFacts, shapBars, shortRun, testBounds, type CurveFacts,
} from '../model/training';
import { Numbered } from './TrainingParts';
import css from './Training.module.css';

const STEPS = [0, 0.2, 0.4, 0.6, 0.8, 1];

function Curve({ f }: { f: CurveFacts }) {
  return (
    <LineChart testId="threshold-curve" height={250} xDomain={[0, 1]} yDomain={[0, 1.15]} pad={{ l: 48, r: 78 }}
      xTicks={STEPS.map((x) => ({ x, label: fmtDec(x, 1) }))} yTicks={STEPS.map((y) => ({ y, label: fmtDec(y, 1) }))}
      series={[
        { label: 'recall', tone: 'teal', points: f.recallLine, dots: false },
        { label: 'precision', tone: 'amber', points: f.precisionLine, dots: false, dashed: true },
      ]}
      markers={[
        { x: f.floor, label: c.floorMark(f.floor), tone: 'amber', anchor: 'end' },
        { x: f.threshold, label: c.thresholdMark(f.threshold), tone: 'coral' },
      ]}
      spots={[{ x: f.threshold, y: f.recall, tone: 'teal' }, { x: f.threshold, y: f.precision, tone: 'amber' }]}
      summary={c.curveSummary(f.points, f.threshold, f.recall, f.precision, f.floor)} />
  );
}

export function Fit({ t, model }: { t: TrainingBody; model: ModelBody | null }) {
  const fit = fitFacts(t);
  const gap = overfitWarnings(t).find((w) => w.name === 'train_val_auc_gap');
  const val = t.registry.sets.val;
  const p = t.model.params;
  const curve = curveFacts(t);
  const bars = shapBars(t, model);
  const shap = t.model.shap ?? model?.shap ?? null;
  const th = t.model.thresholds;
  return (
    <Numbered n={4} eyebrow={c.s4.eyebrow} title={c.s4.title} lead={c.s4.lead(fit, Boolean(gap))}>
      <Card className={css.fitRow}>
        <Stat label={c.trainAuc} value={fmtDec(fit.trainAuc, 3)} note={c.trainAucNote(fit.trainRows)} />
        <Stat label={c.valAuc} value={fmtDec(fit.valAuc, 3)} note={val ? c.valAucNote(val.n_samples, val.n_churned) : undefined} />
        <div className={css.gapStat}>
          <Stat label={c.gap} value={fmtDec(fit.gap, 3)} tone={gap ? 'amber' : undefined} note={c.gapNote(gap?.limit ?? null)} />
          {gap && <Chip word="WARN" />}
        </div>
      </Card>
      <div className={css.three}>
        <Card className={css.cardStack}>
          <div className={css.cardTitle}>{c.paramsTitle(p?.source ?? '', p?.version ?? t.model_version ?? '')}</div>
          <dl className={css.params}>
            {params(t).map((x) => (
              <div key={x.name} className={css.param}><dt>{x.name}</dt><dd>{fmtParam(x.value)}</dd></div>
            ))}
          </dl>
          {p && <p className={css.note}>{c.paramsNote(p.source)}</p>}
          {t.model.mlflow && <p className={css.monoNote}>{c.mlflow(t.model.mlflow.run_id, t.model.mlflow.experiment)}</p>}
        </Card>
        <Card className={css.cardStack}>
          <div className={css.cardTitle}>{c.curveTitle}</div>
          {curve && (
            <>
              <Curve f={curve} />
              <div className={css.legend}>
                <span className={css.key}><span className={css.keyLine} aria-hidden="true" />{c.recallAt(curve.recall)}</span>
                <span className={css.key}><span className={css.keyDash} aria-hidden="true" />{c.precisionAt(curve.precision)}</span>
                <span className={css.dim}>{c.axis}</span>
              </div>
              {th && <p className={css.body14}>{c.curveNote(th.method, th.criteria, curve.points, curve.floor, curve.threshold)}</p>}
            </>
          )}
        </Card>
        <Card className={css.cardStack}>
          <div className={css.cardTitle}>{c.shapTitle}</div>
          <ol className={css.shap} data-testid="shap-bars" aria-label={c.shapAria(bars)}>
            {bars.map((b) => (
              <li key={b.feature} className={css.shapRow} data-engineered={b.engineered}>
                <span className={css.shapHead}>
                  <span className={b.engineered ? css.amber : ''}>{b.feature}{b.engineered && <span className={css.engTag}> · {c.engineeredTag}</span>}</span>
                  <span className={css.shapValue}>{fmtDec(b.value, 3)}</span>
                </span>
                <span className={css.shapTrack} aria-hidden="true">
                  <span className={`${css.fill} ${b.engineered ? css['f-amber'] : css['f-teal']}`} style={{ width: `${Math.max(1.5, b.share * 100)}%` }} />
                </span>
              </li>
            ))}
          </ol>
          {shap && <p className={css.body14}>{c.shapNote(bars.filter((b) => b.engineered).length, bars.length, shap.method, shap.sample, shap.seed)}</p>}
        </Card>
      </div>
    </Numbered>
  );
}

export function Gates({ t, eda, model, project }: { t: TrainingBody; eda: EdaBody | null; model: ModelBody | null; project: string | null }) {
  const gates = gateCards(t);
  const warnings = overfitWarnings(t);
  const sets = metricSets(t);
  const val = t.registry.sets.val;
  const bounds = testBounds(t);
  const met = bounds.every((b) => b.met);
  const ts = t.registry.sets.test_scoreable;
  const all = costFacts(t, model, 'all');
  const scoreable = costFacts(t, model, 'scoreable');
  const reg = registryFacts(t, model);
  const golden = goldenFacts(t, project);
  const looks = Number(t.registry.metrics.test_looks ?? 1);
  return (
    <Numbered n={5} eyebrow={c.s5.eyebrow} title={c.s5.title(gates.length, looks)} lead={c.s5.lead}>
      <Grid min={220}>
        {gates.map((g) => (
          <Card key={g.name} className={css.gate}>
            <span className={css.gateHead}><span className={css.cardTitle}>{c.gateName(g.name)}</span><Chip word={g.passed ? 'PASS' : 'MISSED'} /></span>
            <span className={css.gateValue}>{fmtDec(g.value, 3)}</span>
            <span className={css.gateNote}>{c.gateNote(g.limit)}</span>
            {val && <span className={css.monoNote}>{c.gateCount(g.name, val.true_positives, val.n_churned, val.true_positives + val.false_positives, val.n_samples)}</span>}
          </Card>
        ))}
        {warnings.map((w) => (
          <Card key={w.name} className={css.gate}>
            <span className={css.gateHead}><span className={css.cardTitle}>{c.overfit}</span><Chip word="WARN" /></span>
            <span className={css.gateValue}>{fmtDec(w.value, 3)}</span>
            <span className={css.gateNote}>{c.overfitNote(w.limit)}</span>
          </Card>
        ))}
      </Grid>
      <DataTable caption={c.setsCaption} minWidth={960}
        columns={[
          { key: 'set', label: c.setCols.set, width: '20%' }, { key: 'rows', label: c.setCols.rows, align: 'right' },
          { key: 'churned', label: c.setCols.churned, align: 'right' }, { key: 'auc', label: c.setCols.auc, align: 'right' },
          { key: 'prAuc', label: c.setCols.prAuc, align: 'right' }, { key: 'recall', label: c.setCols.recall, align: 'right' },
          { key: 'precision', label: c.setCols.precision, align: 'right' }, { key: 'f1', label: c.setCols.f1, align: 'right' },
          { key: 'confusion', label: c.setCols.confusion, align: 'right', width: '16%' }, { key: 'cost', label: c.setCols.cost, align: 'right' },
        ]}
        rows={sets.map(({ key, m }) => ({
          set: c.setName(key), rows: <span className="mono">{fmtInt(m.n_samples)}</span>, churned: <span className="mono">{fmtInt(m.n_churned)}</span>,
          auc: <span className="mono">{fmtDec(m.auc_roc, 3)}</span>, prAuc: <span className="mono">{fmtDec(m.pr_auc, 3)}</span>,
          recall: <span className="mono">{fmtDec(m.recall, 3)}</span>, precision: <span className="mono">{fmtDec(m.precision, 3)}</span>,
          f1: <span className="mono">{fmtDec(m.f1, 3)}</span>,
          confusion: <span className={`mono ${css.nowrap}`}>{`${m.true_positives} / ${m.false_positives} / ${m.false_negatives} / ${m.true_negatives}`}</span>,
          cost: <span className="mono">{fmtInt(m.cost_eur)}</span>,
        }))} />
      <div className={css.two}>
        {bounds.length > 0 && (
          <Card className={`${css.colHalf} ${css.cardStack}`}>
            <span className={css.chipLine}><Chip word={met ? 'PASS' : 'MISSED'} /><span className={met ? css.cardTitle : `${css.cardTitle} ${css.amber}`}>{c.boundsTitle(met)}</span></span>
            <p className={css.say}>{c.bounds(bounds)}</p>
            {ts && <p className={css.body14}>{c.scoreable(eda?.tenure0.rate ?? null, ts.auc_roc, ts.n_samples, ts.n_churned)}</p>}
          </Card>
        )}
        <Card className={`${css.colHalf} ${css.cardStack}`}>
          <div className={css.cardTitle}>{c.worthTitle}</div>
          {all && (
            <>
              <div className={css.stats3}>
                <Stat label={c.withModel} value={fmtEur(all.model)} tone="teal" />
                <Stat label={c.nobody} value={fmtEur(all.nobody)} />
                <Stat label={c.reduction} value={fmtPct(all.reduction)} />
              </div>
              <p className={css.note}>{c.assumption(all.fn, all.fp)}</p>
            </>
          )}
          {scoreable && <p className={css.body14}>{c.scoreableCost(scoreable)}</p>}
          <p className={css.chipLine} data-testid="golden-check" data-kind={golden.kind}><Chip word={golden.kind === 'reproduced' && golden.failed ? 'MISMATCH' : c.goldenWord(golden.status)} tone={golden.tone} />
            <span>{golden.kind === 'reproduced'
              ? c.goldenReproduced({ ...golden, runId: golden.runId && shortRun(golden.runId) }, reg.version)
              : c.golden(golden.status, golden.compared, golden.path, reg.version)}</span></p>
          <p className={css.chipLine}><Chip word={reg.stageNow} /><span>{c.registry(reg.version, reg.registeredStage, reg.stageNow, reg.promotedAt)}</span></p>
        </Card>
      </div>
    </Numbered>
  );
}
