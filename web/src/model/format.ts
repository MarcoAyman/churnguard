/** Display formats. The API already formats pane measures (core.stage_view.fmt_value); these cover the screens. */

export const MISSING = '\u2014';
type Num = number | null | undefined;
const missing = (v: unknown): v is null | undefined => v === null || v === undefined || (typeof v === 'number' && Number.isNaN(v));

export const fmtInt = (v: Num): string => (missing(v) ? MISSING : Math.round(v).toLocaleString('en-US'));
export const fmtDec = (v: Num, dp: number): string => (missing(v) ? MISSING : v.toFixed(dp));
export const fmtProb = (v: Num): string => fmtDec(v, 3);
export const fmtPct = (share: Num, dp = 1): string => (missing(share) ? MISSING : `${(share * 100).toFixed(dp)}%`);
export const fmtEur = (v: Num): string => (missing(v) ? MISSING : `${fmtInt(v)} EUR`);
export const fmtMoney = (v: Num): string =>
  missing(v) ? MISSING : v.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
export const fmtP = (p: Num): string => (missing(p) ? MISSING : p < 0.001 ? p.toExponential(1) : p.toPrecision(2));
export const fmtSigned = (v: Num, dp: number): string => (missing(v) ? MISSING : `${v >= 0 ? '+' : ''}${v.toFixed(dp)}`);

const pad = (n: number) => String(n).padStart(2, '0');
export function fmtTs(iso: string | null | undefined): string {
  if (!iso) return MISSING;
  const d = new Date(iso);
  return `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())} UTC`;
}
export const fmtDate = (iso: string | null | undefined): string => (iso ? iso.slice(0, 10) : MISSING);
export const fmtMonthDay = (date: string): string => date.slice(5, 10);
export const shortSha = (sha: string | null | undefined): string => (sha ? `${sha.slice(0, 8)}...${sha.slice(-4)}` : MISSING);
