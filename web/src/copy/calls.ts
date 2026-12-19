// web/src/copy/calls.ts
/** Who to call sentences (spec 8.4). Numbers always come in as arguments. */
import type { TrendFacts } from '../model/calls';
import { fmtDec, fmtEur, fmtInt, fmtPct } from '../model/format';

const lowerFirst = (s: string): string => s.charAt(0).toLowerCase() + s.slice(1);

export const callsCopy = {
  eyebrow: (date: string) => `Sales and marketing · scored as of ${date} (simulated month)`,
  title: 'Who to call first, and what to say.',
  lead: 'Customers are ranked by churn probability. Each one comes with the three reasons behind the score and the offer the rule book picks for those reasons.',
  source: (run: string, version: string | null) => `Scoring run ${run}${version ? `, model ${version}` : ''}.`,
  csv: (n: number) => `Download the call list (CSV, ${fmtInt(n)} rows)`,
  empty: 'No scoring run yet. Start one from Pipeline run.',

  kpiAria: 'Tiers of the latest scoring run',
  range: {
    HIGH: (from: number | null) => `probability ${fmtDec(from, 4)} or more`,
    MEDIUM: (from: number | null, to: number | null) => `${fmtDec(from, 4)} up to ${fmtDec(to, 4)}`,
    LOW: (to: number | null) => `below ${fmtDec(to, 4)}`,
    ONBOARDING: 'new, not scored yet',
  },
  ofScored: (share: number, scored: number) => `${fmtPct(share)} of ${fmtInt(scored)} scored`,
  onboardingRule: (rule: string | null) => (rule ? `rule ${rule} instead of a score` : 'no score'),
  loss: 'Expected loss, EUR',
  lossNote: (n: number, perCustomer: number) => `${fmtInt(n)} on the call list, probability x ${fmtInt(perCustomer)} EUR (assumption)`,

  tableTitle: 'Call these first',
  tableMeta: (shown: number, total: number, byTier: { tier: string; count: number }[], highFirst: boolean) =>
    `rows 1 to ${fmtInt(shown)} of ${fmtInt(total)} · ${byTier.map((t) => `${fmtInt(t.count)} ${t.tier}`).join(', ')}${highFirst ? ', HIGH first' : ''}`,
  tableCaption: 'The call list, ranked by churn probability',
  simulated: 'Simulated customers: the monthly files redraw the held-out customers under new ids, so near-identical profiles get identical scores.',
  flags: (f: { right: number; flagged: number; share: number; scoreableRight: number | null; scoreableFlagged: number | null }) =>
    `On held-out test data, ${f.share === 0.5 ? 'half' : fmtPct(f.share)} of the flags were real churners (${fmtInt(f.right)} of ${fmtInt(f.flagged)})${
      f.scoreableRight === null || f.scoreableFlagged === null ? '' : `; on the customers it actually scores, ${fmtInt(f.scoreableRight)} of ${fmtInt(f.scoreableFlagged)} were`}.`,
  cols: { rank: '#', customer: 'Customer', probability: 'Probability', tier: 'Tier', why: 'Why: top 3 reasons that raise the risk', action: 'What to do', loss: 'Loss EUR' },
  rank: (n: number) => `#${fmtInt(n)}`,
  actionMeta: (rule: string, owner: string, channel: string) => `${rule} · ${owner} · ${channel}`,
  showAll: (n: number) => `Show all ${fmtInt(n)}`,
  showFirst: (n: number) => `Show the first ${fmtInt(n)}`,

  campaigns: (n: number) => `Campaign sizes · ${fmtInt(n)} customers`,
  campaignsAria: 'Customers per offer',
  campaignNote: (cost: number, paid: { action: string; cost: number }[], rules: number, basis: string) =>
    `Total offer cost ${fmtEur(cost)}${paid.length ? ` (${paid.map((p) => `${fmtEur(p.cost)} for ${lowerFirst(p.action)}`).join(', ')})` : ''}. Offers come from an ordered rule book of ${fmtInt(rules)} rules; the first match wins. Costs are placeholders (${basis}) until real campaign values are set.`,

  onboarding: 'New customers',
  onboardingList: 'on the onboarding list',
  onboardingWhat: (rule: { rule_id: string; action: string; owner: string } | null) =>
    `A customer with no tenure or no order yet has no history to score.${rule ? ` They get rule ${rule.rule_id} instead: ${lowerFirst(rule.action)}, owned by ${rule.owner}.` : ''}`,
  onboardingWhy: (churned: number, n: number, rate: number, times: number | null) =>
    `Why it matters: in the training data ${fmtInt(churned)} of ${fmtInt(n)} customers with zero tenure churned (${fmtPct(rate)})${times === null ? '' : `, ${fmtDec(times, 1)} times the average`}.`,

  trend: (runs: number, years: string) => `Share in the HIGH tier · ${fmtInt(runs)} scoring runs, ${years}`,
  trendSummary: (f: TrendFacts) =>
    `Share of scored customers in the HIGH tier over ${f.points.length} scoring runs, from ${fmtPct(f.points[0].y)} to ${fmtPct(f.last.share)}${
      f.switches.length ? `; the version label changes on ${f.switches.map((s) => `run ${s.x + 1} (${s.version})`).join(' and ')}` : ''}.`,
  trendNote: (f: TrendFacts) =>
    `Between ${fmtPct(f.min)} and ${fmtPct(f.max)} of scored customers were HIGH in each run. The share peaked at ${fmtPct(f.peak.share)} on ${f.peak.date} and is ${fmtPct(f.last.share)} in the newest run; ${fmtInt(f.driftRuns)} of ${fmtInt(f.points.length)} runs raised a drift alert: see Monitoring.`,
  sameFile: (versions: string[]) => `${versions.length === 1 ? versions[0] : `${versions.slice(0, -1).join(', ')} and ${versions[versions.length - 1]}`} re-registered the same model file (same sha256) with corrected reference metrics.`,
  trendVersions: (versions: TrendFacts['versions']) =>
    `Model per run: ${versions.map((v) => (v.from === v.to ? `${v.version} on ${v.from}` : `${v.version} from ${v.from} to ${v.to}`)).join('; ')}.`,
};
