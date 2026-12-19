/** Monitoring.dc.html: the alert banner, data and prediction drift, the file contract, cohorts graded against the
 * reference of the model that scored them, the registry and the run heartbeat. Bodies: /api/monitoring,
 * /api/cohorts, /api/model and /api/trend. */
import { useRef } from 'react';
import type { CohortsBody, ModelBody, MonitoringBody, TrendBody } from '../api/types';
import { useClient } from '../app/ConsoleContext';
import { useResource } from '../app/useResource';
import { useWidth } from '../app/useWidth';
import { BarRow } from '../components/BarRow';
import { Card, Grid, Stat } from '../components/Card';
import { Chip } from '../components/Chip';
import { DataTable } from '../components/DataTable';
import { LineChart } from '../components/LineChart';
import { Section } from '../components/Section';
import { Empty, Loaded } from '../components/States';
import { monitoringCopy as c } from '../copy/monitoring';
import { href } from '../model/route';
import { fmtDec, fmtInt, fmtPct, fmtTs, shortSha } from '../model/format';
import {
  alertHeadline, cohortMax, cohortReferences, cohortRows, heartbeat, inputCounts, latestCohort, predictionDrift, productionReference, psiHistory, psiMax, psiTone, quarantineShare, quietInputs, refusedRows, rowsRange, sameFileVersions, STEADY_FEATURE, schemaRows, statusWord, steadyApplies, topAlert, warnedCohorts, type CohortRow, type SchemaRow,
} from '../model/monitoring';
import { toneOf } from '../model/status';
import css from './Monitoring.module.css';

type Bodies = [MonitoringBody | null, CohortsBody, ModelBody, TrendBody];
const REFUSED_SHOWN = 5;

export function Monitoring() {
  const client = useClient();
  const res = useResource<Bodies>(() => Promise.all([client.monitoring(), client.cohorts(), client.model(), client.trend()]), [client]);
  const m = res.status === 'ready' ? res.data[0] : null;
  return (
    <>
      <Section level={1} eyebrow={m ? c.eyebrow(m.run_id, m.as_of_date) : c.eyebrowPlain} title={c.title} lead={c.lead} />
      <Loaded res={res}>
        {([mon, cohorts, model, trend]) => (mon ? <Page m={mon} cohorts={cohorts} model={model} trend={trend} /> : <Empty>{c.empty}</Empty>)}
      </Loaded>
    </>
  );
}

function Page({ m, cohorts, model, trend }: { m: MonitoringBody; cohorts: CohortsBody; model: ModelBody; trend: TrendBody }) {
  return (
    <div className={css.page}>
      <AlertBanner m={m} />
      <div className={css.split}>
        <div className={css.wide}><PsiBars m={m} /></div>
        <div className={css.narrow}>
          <PsiHistoryCard m={m} trend={trend} model={model} />
          <PredictionCard m={m} trend={trend} />
        </div>
      </div>
      <Section title={c.schema.title} lead={c.schema.lead}>
        <div className={css.split}>
          <div className={css.wide}><SchemaTable m={m} /></div>
          <div className={css.narrow}><QuarantineCard m={m} /></div>
        </div>
      </Section>
      <Cohorts m={m} cohorts={cohorts} model={model} />
      <Section title={c.registry.title}>
        <div className={`${css.split} ${css.stretch}`}>
          <div className={css.half}><RegistryCard model={model} /></div>
          <div className={css.half}><EventsCard model={model} /></div>
        </div>
        <Heartbeat m={m} />
      </Section>
    </div>
  );
}

const bannerTone = (level: string | null) => (level === 'critical' || level === 'error' ? 'coral' : level === 'warn' ? 'amber' : 'teal');

function AlertBanner({ m }: { m: MonitoringBody }) {
  const top = topAlert(m.alerts);
  const counts = inputCounts(m.drift);
  const quiet = quietInputs(m.drift);
  const headline = top ? alertHeadline(top, m.drift, m.bands) : null;
  const others = m.alerts.filter((a) => a !== top);
  const steady = steadyApplies(m.alerts);
  return (
    <section className={`${css.banner} ${css[`b-${bannerTone(m.level)}`]}`} data-testid="alert-banner" aria-label={c.banner.label}>
      <div className={css.bannerText}>
        <div className={css.bannerMeta}>
          <Chip word={statusWord(m.level)} />
          <span className={css.metaText}>{top ? c.banner.meta(top.rule, m.alerts.length, m.exit_code) : c.banner.metaNone(m.exit_code)}</span>
        </div>
        <p className={css.headline}>
          {headline === null ? c.banner.none : headline.kind === 'drift' ? c.banner.drift(headline.feature, headline.psi, headline.band, headline.bandValue) : c.banner.other(headline.text)}
        </p>
        {others.length > 0 && (
          <div className={css.others}>
            <span>{c.banner.more}</span>
            <ul>{others.map((a) => <li key={`${a.rule}${a.subject}`} className="mono"><Chip word={statusWord(a.level)} /> {a.message}</li>)}</ul>
          </div>
        )}
        {steady && (
          <>
            <p className={css.steady} data-testid="steady-note"><strong>{c.banner.steadyLead}</strong> {c.banner.steady(STEADY_FEATURE, quiet.count, counts.total - 1)}</p>
            <details className={css.steadyMore}>
              <summary>{c.banner.steadyMore}</summary>
              <p>{c.banner.steadyNote(m.steady_note)}</p>
            </details>
          </>
        )}
        {!steady && top && quiet.max !== null && <p className={css.quiet}>{c.banner.quiet(quiet.count, quiet.max)}</p>}
      </div>
      <div className={css.bannerStats}>
        <Stat label={c.banner.critical} value={fmtInt(counts.critical)} note={c.banner.ofInputs(counts.total)} tone={counts.critical ? 'coral' : undefined} />
        <Stat label={c.banner.warning} value={fmtInt(counts.warning)} note={c.banner.ofInputs(counts.total)} tone={counts.warning ? 'amber' : undefined} />
      </div>
    </section>
  );
}

function PsiBars({ m }: { m: MonitoringBody }) {
  const { warning, critical } = m.bands.psi;
  const max = psiMax(m.drift.map((d) => d.psi));
  const range = rowsRange(m.drift);
  const marks = [{ at: warning, label: c.psi.warning(warning), tone: 'amber' as const }, { at: critical, label: c.psi.critical(critical), tone: 'coral' as const }];
  return (
    <Card testId="psi-bars" className={css.card}>
      <div className={css.cardHead}>
        <h3 className={css.eyebrow}>{c.psi.eyebrow}</h3>
        <div className={css.legend}>
          <span><i className={`${css.tick} ${css.tickAmber}`} aria-hidden="true" />{c.psi.warning(warning)}</span>
          <span><i className={`${css.tick} ${css.tickCoral}`} aria-hidden="true" />{c.psi.critical(critical)}</span>
          <span>{c.psi.scale(max)}</span>
        </div>
      </div>
      <div className={css.bars}>
        {m.drift.map((d) => (
          <BarRow key={d.feature} label={d.feature} value={d.psi} max={max} text={fmtDec(d.psi, 4)} tone={psiTone(d.status)} marks={marks}
            title={c.psi.rowTitle(d.feature, d.kind, d.n_rows)} />
        ))}
      </div>
      {range && <p className={css.foot}>{c.psi.rows(range.min, range.max)}</p>}
    </Card>
  );
}

function PsiHistoryCard({ m, trend, model }: { m: MonitoringBody; trend: TrendBody; model: ModelBody }) {
  const same = sameFileVersions(model.registry);
  const box = useRef<HTMLDivElement>(null);
  const width = useWidth(box, 420);
  const h = psiHistory(trend.runs, m.bands);
  const { warning, critical } = m.bands.psi;
  const plot = Math.max(1, width - 44 - 104);
  const step = Math.max(1, Math.ceil(44 / (plot / Math.max(1, h.points.length - 1))));
  const last = h.points.length - 1;
  const xTicks = h.labels.filter((t) => (last - t.x) % step === 0);
  const yStep = h.yMax > 0.5 ? 0.2 : 0.1;
  // model-switch labels sit at the top of the plot: one step of headroom keeps them off the line
  const yTop = h.switches.length ? Math.round((h.yMax + yStep) * 10) / 10 : h.yMax;
  const yTicks = Array.from({ length: Math.floor(yTop / yStep + 1e-9) + 1 }, (_, i) => Math.round(i * yStep * 10) / 10).map((y) => ({ y, label: fmtDec(y, 1) }));
  return (
    <Card testId="psi-history" className={css.card}>
      <h3 className={css.eyebrow}>{c.history.eyebrow(h.points.length)}</h3>
      <div ref={box}>
        {h.points.length > 0 && (
          <LineChart
            testId="psi-history-chart"
            series={[{ label: c.history.line, tone: 'ice', points: h.points, endLabel: fmtDec(h.points[last].y, 3), dots: false }]}
            spots={h.spots}
            xDomain={[0, Math.max(1, last)]} yDomain={[0, yTop]} pad={{ r: 104 }} xTicks={xTicks} yTicks={yTicks}
            bands={[{ y: warning, label: c.psi.warning(warning), tone: 'amber' }, { y: critical, label: c.psi.critical(critical), tone: 'coral' }]}
            markers={h.switches.map((s) => ({ x: s.x, label: s.version, row: s.row, anchor: s.anchor }))}
            height={230}
            summary={c.history.summary(h.rows.map((r) => ({ date: r.as_of_date, psi: r.max_psi as number })))}
          />
        )}
      </div>
      <p className={css.note}>
        {h.firstCritical ? c.history.crossing(h.firstCritical.date, h.firstCritical.feature, h.staysAbove) : c.history.noCrossing} {c.history.alerts(h.alerts)}
      </p>
      {h.switches.length > 0 && <p className={css.foot}>{c.history.switches}{same.length > 0 && <> {c.history.sameFile(same)}</>}</p>}
      <details className={css.details}>
        <summary>{c.history.table}</summary>
        <DataTable caption={c.history.caption} minWidth={420}
          columns={[
            { key: 'date', label: c.history.columns.date, mono: true },
            { key: 'model', label: c.history.columns.model, mono: true },
            { key: 'psi', label: c.history.columns.psi, align: 'right', mono: true },
            { key: 'feature', label: c.history.columns.feature, mono: true },
            { key: 'alerts', label: c.history.columns.alerts, align: 'right', mono: true },
          ]}
          rows={h.rows.map((r) => ({ date: r.as_of_date, model: r.model_version ?? null, psi: fmtDec(r.max_psi, 3), feature: r.max_psi_feature, alerts: fmtInt(r.alerts_raised) }))}
          rowKey={(_, i) => h.rows[i].run_id} />
      </details>
    </Card>
  );
}

function PredictionCard({ m, trend }: { m: MonitoringBody; trend: TrendBody }) {
  const p = predictionDrift(m, trend.runs);
  const warning = m.bands.psi.warning;
  return (
    <Card className={css.card}>
      <h3 className={css.eyebrow}>{c.prediction.eyebrow}</h3>
      <Grid min={130}>
        <Stat label={c.prediction.scorePsi} value={fmtDec(p.score_psi, 4)} note={c.prediction.scoreNote(p.score_psi, warning)} />
        <Stat label={c.prediction.flagged} value={fmtPct(p.flagged_share, 2)} note={c.prediction.flaggedNote(p.flagged_share_reference, p.ratio)} />
        <Stat label={c.prediction.mean} value={fmtDec(p.mean_probability, 4)} note={c.prediction.meanNote(p.scored)} />
      </Grid>
      {p.score_psi !== null && <p className={css.note}>{c.prediction.verdict(p.score_psi < warning)}</p>}
    </Card>
  );
}

const schemaValue = (r: SchemaRow, v: number | null) => (r.unit === 'pct' ? fmtPct(v, 2) : fmtInt(v));

function SchemaTable({ m }: { m: MonitoringBody }) {
  const rows = schemaRows(m);
  return (
    <DataTable caption={c.schema.caption} minWidth={600} testId="schema-table"
      columns={[
        { key: 'subject', label: c.schema.columns.subject, mono: true },
        { key: 'metric', label: c.schema.columns.metric, mono: true },
        { key: 'value', label: c.schema.columns.value, align: 'right', mono: true },
        { key: 'reference', label: c.schema.columns.reference, align: 'right', mono: true },
        { key: 'status', label: c.schema.columns.status },
      ]}
      rows={rows.map((r) => ({
        subject: r.subjects.length > 1 ? <span title={r.subjects.join(', ')}>{c.schema.group(r.subjects.length)}</span> : r.subject,
        metric: <span className={css.mutedText}>{r.metric}</span>,
        value: schemaValue(r, r.value),
        reference: <span className={css.mutedText}>{r.band !== null ? c.schema.band(r.band) : schemaValue(r, r.reference)}</span>,
        status: <Chip word={statusWord(r.status)} />,
      }))}
      rowKey={(_, i) => `${rows[i].subject}/${rows[i].metric}`} />
  );
}

function QuarantineCard({ m }: { m: MonitoringBody }) {
  const q = m.quarantine;
  const rows = refusedRows(m, REFUSED_SHOWN);
  const more = q.rows_quarantined - rows.length;
  return (
    <Card className={css.card} testId="quarantine">
      <h3 className={css.eyebrow}>{c.quarantine.eyebrow}</h3>
      <div className={css.bigLine}>
        <span className={css.big}>{fmtInt(q.rows_quarantined)}</span>
        <span className={css.bigNote}>{c.quarantine.of(q.rows_received)}</span>
      </div>
      <p className={css.foot}>{c.quarantine.share(quarantineShare(m), m.bands.quarantine_rate.warning)}</p>
      {rows.length === 0 ? <p className={css.note}>{c.quarantine.none}</p> : (
        <ul className={css.refused}>
          {rows.map((r) => (
            <li key={r.row}>
              <span className={css.refusedRow}>{c.quarantine.row(r.row, r.customer)}</span>
              <span className={css.refusedWhy}>{r.checks.map((k) => c.quarantine.check(k.column, k.value, k.check)).join('; ')}</span>
            </li>
          ))}
        </ul>
      )}
      {more > 0 && <a className={css.link} href={href({ view: 'db', object: 'quarantine_rows' })}>{c.quarantine.more(more)}</a>}
      <p className={css.foot}>{c.quarantine.note}</p>
    </Card>
  );
}

function MetricBar({ metric, value, refValue, warn, max }: { metric: string; value: number | null; refValue: number | null; warn: number | null; max: number }) {
  const at = (v: number) => `${Math.min(1, Math.max(0, v / max)) * 100}%`;
  return (
    <span className={css.metric} role="img" aria-label={c.cohorts.bar(metric, value, refValue, warn)}>
      <span className={css.mTrack} aria-hidden="true">
        {value !== null && <span className={css.mBar} style={{ width: at(value) }} />}
        {warn !== null && <span className={css.mWarn} style={{ left: at(warn) }} />}
        {refValue !== null && <span className={css.mRef} style={{ left: at(refValue) }} />}
      </span>
      <span className={css.mValue}>{fmtDec(value, 3)}</span>
    </span>
  );
}

function Cohorts({ m, cohorts, model }: { m: MonitoringBody; cohorts: CohortsBody; model: ModelBody }) {
  const rows = cohortRows(cohorts, m.bands);
  const max = cohortMax(rows);
  const refs = cohortReferences(cohorts.cohorts);
  const prodVersion = model.production?.version ?? null;
  const prod = productionReference(m, prodVersion);
  const latest = latestCohort(cohorts);
  const warned = warnedCohorts(rows);
  const showProd = prod && !refs.some((r) => r.model === prodVersion);
  return (
    <Section title={c.cohorts.title} lead={c.cohorts.lead(m.bands.performance.warning_drop)}>
      {rows.length === 0 ? <Empty>{c.cohorts.empty}</Empty> : (
        <>
          <p className={css.verdict}>
            {c.cohorts.verdict(warned.map((r) => r.date), rows.length)} {c.cohorts.waiting(cohorts.waiting)}
          </p>
          <DataTable caption={c.cohorts.caption} minWidth={1040} testId="cohort-table"
            columns={[
              { key: 'date', label: c.cohorts.columns.date, mono: true },
              { key: 'model', label: c.cohorts.columns.model, mono: true },
              { key: 'labelled', label: c.cohorts.columns.labelled, align: 'right', mono: true },
              { key: 'churned', label: c.cohorts.columns.churned, align: 'right', mono: true },
              { key: 'confusion', label: c.cohorts.columns.confusion, align: 'right', mono: true },
              { key: 'recall', label: c.cohorts.columns.recall, width: '19%' },
              { key: 'precision', label: c.cohorts.columns.precision, width: '19%' },
              { key: 'cost', label: c.cohorts.columns.cost, align: 'right', mono: true },
              { key: 'status', label: c.cohorts.columns.status },
            ]}
            rows={rows.map((r) => cohortCells(r, max))}
            rowKey={(_, i) => rows[i].id} />
          <div className={css.refs}>
            <h3 className={css.eyebrow}>{c.cohorts.refsTitle}</h3>
            <ul>
              {refs.map((r) => <li key={r.model ?? ''}><span className={css.refModel}>{r.model ?? '\u2014'}</span><span>{c.cohorts.ref(r)}{r.model && c.cohorts.refWhy[r.model] && <span className={css.refWhy}>{c.cohorts.refWhy[r.model]}</span>}</span></li>)}
              {showProd && prod && <li><span className={css.refModel}>{prod.model}</span><span>{c.cohorts.ref(prod)} · {c.cohorts.production}{c.cohorts.refWhy[prod.model ?? ''] && <span className={css.refWhy}>{c.cohorts.refWhy[prod.model ?? '']}</span>}</span></li>}
            </ul>
            <p className={css.foot}>{c.cohorts.minChurners(m.bands.performance.min_churners)}</p>
          </div>
        </>
      )}
      {latest && (
        <Card className={css.card} testId="latest-cohort">
          <div className={css.cardHead}>
            <h3 className={css.eyebrow}>{c.cohorts.latest}</h3>
            <span className={css.metaText}>{c.cohorts.latestOf(latest.date, latest.model)}</span>
          </div>
          <Grid min={170}>
            <Stat label={c.cohorts.auc} value={fmtDec(latest.auc_roc, 3)} note={c.cohorts.aucNote(latest.labelled)} />
            <Stat label={c.cohorts.brier} value={fmtDec(latest.brier, 3)} note={c.cohorts.brierNote} />
            <Stat label={c.cohorts.loaded} value={fmtInt(latest.outcomes_loaded)} note={c.cohorts.loadedNote(latest.linked, latest.unlinked)} />
            <Stat label={c.cohorts.deactivated} value={fmtInt(latest.deactivated)} note={c.cohorts.deactivatedNote} />
          </Grid>
        </Card>
      )}
    </Section>
  );
}

function cohortCells(r: CohortRow, max: number) {
  return {
    date: <span className={css.nowrap}>{r.date}</span>,
    model: r.modelChanged && r.model ? <span className={`${css.newModel} ${css.nowrap}`} title={c.cohorts.newModel(r.model)}>{'\u2192'} {r.model}</span> : r.model,
    labelled: fmtInt(r.labelled),
    churned: fmtInt(r.churned),
    confusion: <span className={css.mutedText}>{`${r.tp} / ${r.fp} / ${r.fn} / ${r.tn}`}</span>,
    recall: <MetricBar metric={c.cohorts.columns.recall} value={r.recall} refValue={r.refRecall} warn={r.warnRecall} max={max} />,
    precision: <MetricBar metric={c.cohorts.columns.precision} value={r.precision} refValue={r.refPrecision} warn={r.warnPrecision} max={max} />,
    cost: fmtInt(r.cost),
    status: <span title={c.cohorts.statusTitle(statusWord(r.recallStatus), statusWord(r.precisionStatus))}><Chip word={statusWord(r.status)} /></span>,
  };
}

function RegistryCard({ model }: { model: ModelBody }) {
  const p = model.production;
  if (!p) return <Card className={css.card}><h3 className={css.eyebrow}>{c.registry.eyebrow}</h3><p className={css.note}>{c.registry.empty}</p></Card>;
  const kv: [string, string][] = [
    [c.registry.promoted, fmtTs(p.promoted_at)],
    [c.registry.thresholds, `${fmtDec(p.decision_threshold, 4)} / ${fmtDec(p.medium_floor, 4)}`],
    [c.registry.rows, `${fmtInt(p.train_rows)} / ${fmtInt(p.val_rows)} / ${fmtInt(p.test_rows)}`],
    [c.registry.sha, shortSha(p.model_sha256)],
    [c.registry.mlflow, p.mlflow_run_id ? p.mlflow_run_id.slice(0, 8) : '\u2014'],
    [c.registry.trainedBy, p.trained_by_run_id ? p.trained_by_run_id.slice(0, 8) : '\u2014'],
  ];
  return (
    <Card className={css.card} testId="registry">
      <h3 className={css.eyebrow}>{c.registry.eyebrow}</h3>
      <div className={css.version}>
        <span className={css.versionName}>{p.version}</span>
        <Chip word={p.stage} />
      </div>
      <dl className={css.kv}>
        {kv.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
      </dl>
      <h4 className={css.sub}>{c.registry.versions}</h4>
      <ul className={css.versions}>
        {[...model.registry].reverse().map((r) => (
          <li key={r.version}>
            <span className={css.vName}>{r.version}</span>
            <Chip word={r.stage} tone={r.stage === 'archived' ? 'dim' : toneOf(r.stage)} />
            <span className={css.vSha}>{shortSha(r.model_sha256)}</span>
            <span className={css.vDates}>{c.registry.registered(r.registered_at)}{r.archived_at ? ` · ${c.registry.archived(r.archived_at)}` : ''}</span>
          </li>
        ))}
      </ul>
    </Card>
  );
}

function EventsCard({ model }: { model: ModelBody }) {
  return (
    <Card className={css.card} testId="registry-events">
      <h3 className={css.eyebrow}>{c.registry.events}</h3>
      <ol className={css.events}>
        {model.registry_events.map((e, i) => (
          <li key={`${e.created_at}${i}`}>
            <span className={css.eventTime}>{fmtTs(e.created_at)}</span>
            <span className={css.eventText}>{c.registry.event(e.message)}</span>
          </li>
        ))}
      </ol>
    </Card>
  );
}

function Heartbeat({ m }: { m: MonitoringBody }) {
  const hb = heartbeat(m);
  const what = (b: (typeof hb.newest)[number]) =>
    b.status === 'failed' ? c.heartbeat.failedRun
      : b.type === 'scoring' ? c.heartbeat.scoring(b.run.rows_received, b.run.customers_scored, b.run.alerts_raised)
        : b.type === 'labels' ? c.heartbeat.labels(b.run.outcomes_loaded) : c.heartbeat.training;
  return (
    <Card className={css.card} testId="heartbeat">
      <h3 className={css.eyebrow}>{c.heartbeat.eyebrow(hb.newest.length)}</h3>
      <div className={css.hbStats}>
        <Stat label={c.heartbeat.completed} value={fmtInt(hb.completed)} tone="teal" />
        <Stat label={c.heartbeat.failed} value={fmtInt(hb.failed)} tone={hb.failed ? 'coral' : undefined} />
        <Stat label={c.heartbeat.last} value={<span className={css.lastTs}>{fmtTs(hb.lastFinished)}</span>} />
        <div className={css.levels}>
          <span className={css.levelsLabel}>{c.heartbeat.levels}</span>
          <span className={css.levelChips}>
            {Object.entries(hb.levels).map(([level, n]) => <span key={level} className={css.levelCount}><Chip word={level} /> {fmtInt(n)}</span>)}
          </span>
        </div>
      </div>
      <div className={css.strip} role="img" aria-label={c.heartbeat.strip(hb.oldest.map((b) => ({ type: b.type, level: b.level, date: b.startedAt.slice(0, 10) })))}>
        {hb.oldest.map((b) => (
          <span key={b.runId} className={`${css.beat} ${css[`t-${toneOf(b.level)}`]}`} title={c.heartbeat.cell(b.type, b.runId, b.level)}>
            {c.heartbeat.letters[b.type] ?? '?'}
          </span>
        ))}
      </div>
      <p className={css.foot}>{c.heartbeat.legend}</p>
      <DataTable caption={c.heartbeat.caption} minWidth={760} maxHeight={420}
        columns={[
          { key: 'type', label: c.heartbeat.columns.type },
          { key: 'run', label: c.heartbeat.columns.run, mono: true },
          { key: 'level', label: c.heartbeat.columns.level },
          { key: 'took', label: c.heartbeat.columns.took, align: 'right', mono: true },
          { key: 'what', label: c.heartbeat.columns.what },
        ]}
        rows={hb.newest.map((b) => ({
          type: b.type,
          run: <span className={css.mutedText}>{b.runId}</span>,
          level: <Chip word={b.level} />,
          took: c.heartbeat.took(b.duration),
          what: <span className={css.mutedText}>{what(b)}</span>,
        }))}
        rowKey={(_, i) => hb.newest[i].runId} />
    </Card>
  );
}
