/** Who to call design: who to call first and what to say, from the newest completed scoring run. Bodies: /api/risk,
 * /api/trend, /api/eda (the tenure-0 churn rate of the training split) and /api/model (how many test flags were
 * churners; optional, its failure does not block the page). Under 600 px the call rows become stacked cards. */
import { useId, useState } from 'react';
import { useClient } from '../app/ConsoleContext';
import { useMedia } from '../app/useMedia';
import { useResource, type Resource } from '../app/useResource';
import { Card } from '../components/Card';
import { Chip } from '../components/Chip';
import { DataTable } from '../components/DataTable';
import { LineChart } from '../components/LineChart';
import { Section } from '../components/Section';
import { Loaded } from '../components/States';
import { callsCopy as c } from '../copy/calls';
import type { CallRow, EdaBody, ModelBody, RiskBody, TrendBody } from '../api/types';
import { callCsv, callMix, campaigns, csvName, flagFacts, sparseLabels, tierKpis, trendFacts, visibleCalls, type TierKpi } from '../model/calls';
import { fmtDec, fmtInt, fmtMoney, fmtPct } from '../model/format';
import { sameFileVersions } from '../model/monitoring';
import { timesAverage } from '../model/training';
import css from './Calls.module.css';

interface CallsData { risk: RiskBody; trend: TrendBody; eda: EdaBody | null; model: ModelBody | null }

const FIRST = 8;
const MARK = { HIGH: 'coral', MEDIUM: 'amber', LOW: 'ice', ONBOARDING: 'lilac' } as const;

/** The call list as a CSV file, built in the browser from the body (so it works in snapshot mode too). */
function download(risk: RiskBody) {
  const url = URL.createObjectURL(new Blob([callCsv(risk)], { type: 'text/csv;charset=utf-8' }));
  const a = document.createElement('a');
  a.href = url;
  a.download = csvName(risk);
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function rangeNote(k: TierKpi): string {
  switch (k.tier) {
    case 'HIGH': return c.range.HIGH(k.from);
    case 'MEDIUM': return c.range.MEDIUM(k.from, k.to);
    case 'LOW': return c.range.LOW(k.to);
    default: return c.range.ONBOARDING;
  }
}

function Kpis({ risk }: { risk: RiskBody }) {
  return (
    <div className={css.kpis} data-testid="calls-kpis" role="group" aria-label={c.kpiAria}>
      {tierKpis(risk).map((k) => (
        <Card key={k.tier} className={css.kpi}>
          <span className={css.kpiLabel}><span className={`${css.mark} ${css[MARK[k.tier]]}`} aria-hidden="true" />{k.tier}</span>
          <span className={css.kpiValue}>{fmtInt(k.count)}</span>
          <span className={css.kpiNote}>{rangeNote(k)}</span>
          <span className={css.kpiSub}>{k.share === null ? c.onboardingRule(risk.onboarding.rule?.rule_id ?? null) : c.ofScored(k.share, risk.scored)}</span>
        </Card>
      ))}
      <Card className={css.kpi}>
        <span className={css.kpiLabel}><span className={`${css.mark} ${css.white}`} aria-hidden="true" />{c.loss}</span>
        <span className={css.kpiValue}>{fmtInt(risk.call_list_total.expected_loss_eur)}</span>
        <span className={css.kpiNote}>{c.lossNote(risk.call_list_total.customers, risk.loss_per_customer_eur)}</span>
      </Card>
    </div>
  );
}

const Probability = ({ r }: { r: CallRow }) => (
  <span className={css.prob}>
    <span className={`mono ${css.probValue}`}>{fmtDec(r.probability, 3)}</span>
    <span className={css.probTrack} aria-hidden="true"><span className={`${css.probFill} ${css[MARK[r.tier as keyof typeof MARK] ?? 'ice']}`} style={{ width: `${r.probability * 100}%` }} /></span>
  </span>
);
const Reasons = ({ r }: { r: CallRow }) => <ol className={css.why}>{r.reasons.map((reason, i) => <li key={i}>{reason}</li>)}</ol>;
const Action = ({ r }: { r: CallRow }) => (
  <span className={css.action}>
    <span>{r.action}</span>
    <span className={css.actionMeta}>{c.actionMeta(r.rule_id, r.owner, r.channel)}</span>
  </span>
);

/** A phone shows each call as a card: rank, customer, probability and tier, then the reasons, the action and the loss. */
function CallCards({ rows }: { rows: CallRow[] }) {
  return (
    <ol className={css.cards} data-testid="call-table" aria-label={c.tableCaption}>
      {rows.map((r) => (
        <li key={r.customer_id} className={css.callCard}>
          <div className={css.cardTop}>
            <span className={`mono ${css.rank}`}>{c.rank(r.rank)}</span>
            <span className={`mono ${css.customer}`}>{r.customer_id}</span>
            <Chip word={r.tier} />
          </div>
          <Probability r={r} />
          <div className={css.cardBlock}><span className={css.cardLabel}>{c.cols.why}</span><Reasons r={r} /></div>
          <div className={css.cardBlock}><span className={css.cardLabel}>{c.cols.action}</span><Action r={r} /></div>
          <div className={css.cardLoss}><span className={css.cardLabel}>{c.cols.loss}</span><span className="mono">{fmtMoney(r.expected_loss_eur)}</span></div>
        </li>
      ))}
    </ol>
  );
}

function CallTable({ risk, model }: { risk: RiskBody; model: ModelBody | null }) {
  const [all, setAll] = useState(false);
  const id = useId();
  const narrow = useMedia('(max-width: 600px)');
  const flags = flagFacts(risk, model);
  const rows = visibleCalls(risk, all, FIRST);
  const mix = callMix(risk);
  const high = mix.byTier.find((t) => t.tier === 'HIGH')?.count ?? 0;
  return (
    <section className={css.list} aria-labelledby={`${id}h`}>
      <div className={css.listHead}>
        <h2 id={`${id}h`} className={css.h2}>{c.tableTitle}</h2>
        <span className={css.meta}>{c.tableMeta(rows.length, mix.total, mix.byTier, high > 0 && mix.leadingHigh === high)}</span>
      </div>
      <div className={css.quiet}>
        <p>{c.simulated}</p>
        {flags && <p data-testid="call-flags">{c.flags(flags)}</p>}
      </div>
      <div id={`${id}t`}>
        {narrow ? <CallCards rows={rows} /> : <DataTable testId="call-table" caption={c.tableCaption} minWidth={1060} rowKey={(_, i) => rows[i].customer_id}
          columns={[
            { key: 'rank', label: c.cols.rank, align: 'right', width: '4%' }, { key: 'customer', label: c.cols.customer, width: '12%' },
            { key: 'probability', label: c.cols.probability, width: '12%' }, { key: 'tier', label: c.cols.tier, width: '9%' },
            { key: 'why', label: c.cols.why, width: '31%' }, { key: 'action', label: c.cols.action, width: '23%' },
            { key: 'loss', label: c.cols.loss, align: 'right', width: '9%' },
          ]}
          rows={rows.map((r) => ({
            rank: <span className="mono">{r.rank}</span>,
            customer: <span className={`mono ${css.customer}`}>{r.customer_id}</span>,
            probability: <Probability r={r} />,
            tier: <Chip word={r.tier} />,
            why: <Reasons r={r} />,
            action: <Action r={r} />,
            loss: <span className="mono">{fmtMoney(r.expected_loss_eur)}</span>,
          }))} />}
      </div>
      {risk.call_list.length > FIRST && (
        <button type="button" className={css.more} aria-expanded={all} aria-controls={`${id}t`} onClick={() => setAll((v) => !v)}>
          {all ? c.showFirst(FIRST) : c.showAll(risk.call_list.length)}
        </button>
      )}
    </section>
  );
}

function Campaigns({ risk }: { risk: RiskBody }) {
  const k = campaigns(risk);
  return (
    <Card className={css.side}>
      <div className={css.cardTitle}>{c.campaigns(k.customers)}</div>
      <ul className={css.campaigns} aria-label={c.campaignsAria}>
        {k.bars.map((b) => (
          <li key={b.ruleId} className={css.campaign}>
            <span className={css.campaignHead}>
              <span><span className={css.rule}>{b.ruleId}</span> {b.action}</span>
              <span className={css.count}>{fmtInt(b.customers)}</span>
            </span>
            <span className={css.campaignTrack} aria-hidden="true"><span className={css.campaignFill} style={{ width: `${Math.max(1.5, b.share * 100)}%` }} /></span>
          </li>
        ))}
      </ul>
      <p className={css.note}>{c.campaignNote(k.cost, k.paid, risk.offer_rules, k.basis)}</p>
    </Card>
  );
}

function Onboarding({ risk, eda }: { risk: RiskBody; eda: EdaBody | null }) {
  const z = eda?.tenure0;
  return (
    <Card className={css.side}>
      <div className={`${css.cardTitle} ${css.lilacText}`}>{c.onboarding}</div>
      <div className={css.onboardBig}><span className={css.bigNumber}>{fmtInt(risk.tiers.ONBOARDING)}</span><span className={css.bigWord}>{c.onboardingList}</span></div>
      <p className={css.say}>{c.onboardingWhat(risk.onboarding.rule)}</p>
      {z && z.rate !== null && <p className={css.body14}>{c.onboardingWhy(z.churned, z.n, z.rate, timesAverage(z.rate, eda?.churn_rate ?? null))}</p>}
    </Card>
  );
}

/** Model-switch markers: a label sits left of its line in the right half of the chart (right of it at the newest
 * run, where the padding leaves room); a label on the same side as the one before it drops a row. */
function markers(switches: { x: number; version: string }[], n: number) {
  const side = (x: number) => (x <= (n - 1) / 2 || x === n - 1 ? ('start' as const) : ('end' as const));
  let row = 0;
  return switches.map((s, i) => {
    const anchor = side(s.x);
    row = i > 0 && side(switches[i - 1].x) === anchor ? (row + 1) % 2 : 0;
    return { x: s.x, label: s.version, tone: 'ice' as const, anchor, row };
  });
}

function Trend({ trend, model }: { trend: TrendBody; model: ModelBody | null }) {
  const f = trendFacts(trend);
  if (!f) return null;
  const n = f.points.length;
  return (
    <Card className={css.side}>
      <div className={css.cardTitle}>{c.trend(n, f.years)}</div>
      <LineChart testId="trend-chart" height={210} xDomain={[0, Math.max(1, n - 1)]} yDomain={f.domain} pad={{ l: 40, r: 50 }}
        xTicks={sparseLabels(f.labels)} yTicks={f.ticks.map((y) => ({ y, label: fmtPct(y, 0) }))}
        series={[{ label: 'share HIGH', tone: 'coral', points: f.points, endLabel: fmtPct(f.last.share) }]}
        markers={markers(f.switches, n)}
        summary={c.trendSummary(f)} />
      <p className={css.body14}>{c.trendNote(f)}</p>
      {f.versions.length > 0 && <p className={css.monoNote}>{c.trendVersions(f.versions)}</p>}
      {f.switches.length > 0 && model && sameFileVersions(model.registry).length > 0 && <p className={css.note}>{c.sameFile(sameFileVersions(model.registry))}</p>}
    </Card>
  );
}

function Page({ data }: { data: CallsData }) {
  const { risk } = data;
  return (
    <>
      <div className={css.head}>
        <Section level={1} eyebrow={c.eyebrow(risk.as_of_date)} title={c.title} lead={c.lead}>
          <p className={css.source}>{c.source(risk.run_id, risk.model_version)}</p>
        </Section>
        <button type="button" className={css.csv} data-testid="call-csv" onClick={() => download(risk)} disabled={!risk.call_list.length}>
          <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 2 V10 M4.5 7 L8 10.5 L11.5 7 M3 13.5 H13" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg>
          {c.csv(risk.call_list.length)}
        </button>
      </div>
      <Kpis risk={risk} />
      <CallTable risk={risk} model={data.model} />
      <div className={css.sides}>
        <Campaigns risk={risk} />
        <Onboarding risk={risk} eda={data.eda} />
        <Trend trend={data.trend} model={data.model} />
      </div>
    </>
  );
}

function useCallsData(): Resource<CallsData | null> & { retry: () => void } {
  const client = useClient();
  const risk = useResource(() => client.risk(), [client]);
  const trend = useResource(() => client.trend(), [client]);
  const eda = useResource(() => client.eda(), [client]);
  const model = useResource(() => client.model(), [client]);
  const parts = [risk, trend, eda];
  const retry = () => parts.forEach((p) => p.retry());
  const failed = parts.find((p) => p.status === 'error');
  if (failed?.status === 'error') return { status: 'error', data: null, error: failed.error, retry };
  if (risk.status !== 'ready' || trend.status !== 'ready' || eda.status !== 'ready') return { status: 'loading', data: null, error: null, retry };
  const known = model.status === 'ready' ? model.data : null;
  return { status: 'ready', data: risk.data ? { risk: risk.data, trend: trend.data, eda: eda.data, model: known } : null, error: null, retry };
}

export function Calls() {
  const res = useCallsData();
  return <Loaded res={res} empty={c.empty}>{(data) => <Page data={data} />}</Loaded>;
}
