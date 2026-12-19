/** Overview design: hero, latest scoring card, three plain-word cards, the duplicate-customer leak with the honest
 * test numbers, and nine stage cards in three families. Every number comes from /api/overview. */
import { useClient } from '../app/ConsoleContext';
import { useCountUp } from '../app/useCountUp';
import { useResource } from '../app/useResource';
import { Card, Stat } from '../components/Card';
import { Chip } from '../components/Chip';
import { Section } from '../components/Section';
import { Loaded } from '../components/States';
import { overviewCopy as c } from '../copy/overview';
import type { LatestScoring, OverviewBody } from '../api/types';
import { fmtDec, fmtInt, fmtPct } from '../model/format';
import { caught, leakSplit, roughFraction, stageFact, tierRows } from '../model/overview';
import { family } from '../model/stages';
import { toneOf } from '../model/status';
import css from './Overview.module.css';

type Dataset = NonNullable<NonNullable<OverviewBody['results']>['dataset']>;

/** Marked data-counting until it shows the final value, so a review screenshot can wait for it. */
function CountUp({ value }: { value: number }) {
  const shown = useCountUp(value);
  return <span data-counting={shown === value ? undefined : 'true'}>{fmtInt(shown)}</span>;
}

/** Copy marks the numbers it wants bold with **...**. */
function Marked({ text }: { text: string }) {
  return <>{text.split('**').map((part, i) => (i % 2 ? <strong key={i} className={css.strong}>{part}</strong> : part))}</>;
}

const TIER_CLASS = { HIGH: 'high', MEDIUM: 'medium', LOW: 'low' } as const;

function LatestCard({ s }: { s: LatestScoring }) {
  const top = s.alerts[0];
  const tiers = tierRows(s);
  return (
    <div className={`${css.latest} cg-in`} data-testid="overview-latest">
      <div className={css.latestHead}>
        <span className={css.latestEyebrow}>{c.latest}</span>
        <span className={css.asOf}>{c.asOf(s.as_of_date)}</span>
      </div>
      <div className={css.scored}>
        <span className={css.big}><CountUp value={s.scored} /></span>
        <span className={css.scoredWord}>{c.scored}</span>
      </div>
      <div className={css.tierBar} role="img" aria-label={c.tierSplit(tiers.map((t) => `${t.tier} ${fmtInt(t.count)}`).join(', '))}>
        {tiers.map((t) => (
          <span key={t.tier} className={css[TIER_CLASS[t.tier]]} style={t.tier === 'LOW' ? { flex: 1 } : { width: `${t.share * 100}%` }} />
        ))}
      </div>
      <div className={css.tiers}>
        {tiers.map((t, i) => (
          <div key={t.tier} className={css.tier}>
            <span className={css.tierLabel}><span className={`${css.tierMark} ${css[TIER_CLASS[t.tier]]}`} aria-hidden="true" />{t.tier}</span>
            <span className={css.tierValue}><CountUp value={t.count} /></span>
            <span className={css.tierNote}>{i === 0 ? c.ofScored(t.share) : fmtPct(t.share)}</span>
          </div>
        ))}
      </div>
      <div className={css.latestFoot}>
        <p><Marked text={c.callList(s.call_list, s.expected_loss_eur)} /><span className={css.dimText}>{c.assumption(s.loss_per_customer_eur)}</span></p>
        <p><Marked text={c.onboarding(s.onboarding)} /></p>
        <p className={css.alert}>
          <Chip word={s.level ?? 'ok'} />
          <span>{top ? c.alert(s.alerts.length, top.message) : c.noAlert}</span>
        </p>
      </div>
    </div>
  );
}

function Hero({ data }: { data: OverviewBody }) {
  return (
    <section className={css.hero}>
      <div className={css.heroGrid}>
        <div className={css.heroText}>
          <div className={css.heroEyebrow}>{c.eyebrow}</div>
          <h1 data-testid="page-title" className={css.h1}>
            {c.title} <span className={css.accent}>{c.titleAccent}</span>
          </h1>
          <p className={css.lead}>{c.lead}</p>
          <div className={css.actions}>
            <a className={css.primary} href="#/run">
              <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><path d="M2 1 L12 7 L2 13 Z" fill="currentColor" /></svg>
              {c.runProject}
            </a>
            <a className={css.secondary} href="#/calls">{c.seeCalls}</a>
          </div>
        </div>
        {data.latest_scoring ? <LatestCard s={data.latest_scoring} /> : <div className={css.latest}><p>{c.noScoring}</p></div>}
      </div>
    </section>
  );
}

const CARD_TONES = ['coral', 'amber', 'teal'] as const;
const FAMILY_TONES = ['teal', 'amber', 'coral'] as const;

function LeakBar({ d }: { d: Dataset }) {
  const s = leakSplit(d);
  return (
    <Card className={css.leakCard}>
      <div className={css.leakBar} role="img" aria-label={c.leakAria(s.kept, d.raw_rows, s.removed)}>
        <span className={css.leakKept} style={{ width: `${s.keptShare * 100}%` }} />
        <span className={css.leakRemoved} />
      </div>
      <div className={css.leakLegend}>
        <span className={css.keptText}>{c.kept(s.kept, s.keptShare)}</span>
        <span className={css.removedText}>{c.removed(s.removed, s.removedShare)}</span>
      </div>
    </Card>
  );
}

function Leak({ r }: { r: NonNullable<OverviewBody['results']> }) {
  const d = r.dataset!;
  const t = r.model.test!;
  const v = r.model.val!;
  const ts = r.model.test_scoreable;
  const counts = caught(t);
  const sc = ts ? caught(ts) : null;
  return (
    <section className={css.leakSection} data-testid="overview-leak">
      <div className={css.leakText}>
        <div className={css.sectionEyebrow}>{c.leakEyebrow}</div>
        <h2 className={css.h2}>{c.leakTitle(roughFraction(leakSplit(d).removedShare))}</h2>
        <p className={css.prose}>{c.leakBody(d.raw_rows, d.customers, d.copies_removed)}</p>
        <p className={css.prose}>{c.leakFix}</p>
      </div>
      <div className={css.leakFigures}>
        <LeakBar d={d} />
        <div className={css.testStats}>
          <Stat label={c.testAuc} value={fmtDec(t.auc_roc, 3)} note={c.testAucNote(t.n_samples ?? 0)} />
          <Stat label={c.testRecall} value={fmtDec(t.recall, 3)} note={c.testRecallNote(counts.caught, t.n_churned ?? 0)} />
          <Stat label={c.testPrecision} value={fmtDec(t.precision, 3)} note={c.testPrecisionNote(counts.right, t.flagged ?? 0)} />
        </div>
        <p className={css.small}>
          {c.validation((v.auc_roc ?? 0) > (t.auc_roc ?? 0), v.auc_roc ?? 0, v.recall ?? 0, v.precision ?? 0)}{' '}
          {ts && sc && c.scoreable({
            auc: ts.auc_roc ?? 0, recall: ts.recall ?? 0, caught: sc.caught, churners: ts.n_churned ?? 0,
            precision: ts.precision ?? 0, right: sc.right, flagged: ts.flagged ?? 0, n: ts.n_samples ?? 0,
          })}
        </p>
      </div>
    </section>
  );
}

function Body({ data }: { data: OverviewBody }) {
  const r = data.results;
  const d = r?.dataset;
  return (
    <>
      <Hero data={data} />

      {d && (
        <div className={css.cards}>
          {c.cards.map((card, i) => (
            <Card key={card.eyebrow} className={css.plainCard}>
              <div className={`${css.cardEyebrow} ${css[CARD_TONES[i]]}`}>{card.eyebrow}</div>
              <p className={css.cardBody}>{card.body(d.churners, d.customers, d.churn_rate)}</p>
            </Card>
          ))}
        </div>
      )}

      {r && d && r.model.test && r.model.val && <Leak r={r} />}
      {!r && <Card className={css.noResults}><p>{c.noResults}</p></Card>}

      <Section eyebrow={c.loopEyebrow} eyebrowTone="teal" title={c.loopTitle(data.stages.length)} testId="overview-stages">
        <ul className={css.families} aria-label={c.loopEyebrow}>
          {c.families.map((f, i) => (
            <li key={f}><span className={`${css.dot} ${css[`bg-${FAMILY_TONES[i]}`]}`} aria-hidden="true" />{f}</li>
          ))}
        </ul>
        <ol className={css.stages}>
          {data.stages.map((card) => (
            <li key={card.name} className={css.stage}>
              <div className={css.stageHead}>
                <span className={`${css.stageN} ${css[`bg-${family(card.number)}`]}`}>{card.number}</span>
                <span className={css.stageName}>{c.stages[card.number]?.[0] ?? card.name}</span>
                <Chip word={card.state} tone={toneOf(card.state)} />
              </div>
              {card.warnings?.[0] && card.state !== 'OK' && <p className={css.stageWarn} data-tone={toneOf(card.state)} data-testid="stage-warning">{card.warnings[0]}</p>}
              <p className={css.stageText}>{c.stages[card.number]?.[1]}</p>
              <p className={`${css.stageFact} ${css[family(card.number)]}`}>{stageFact(card, data.latest_scoring)}</p>
            </li>
          ))}
        </ol>
      </Section>
    </>
  );
}

export function Overview() {
  const client = useClient();
  const res = useResource(() => client.overview(), [client]);
  return <Loaded res={res}>{(data) => <Body data={data} />}</Loaded>;
}
