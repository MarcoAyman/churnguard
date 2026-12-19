/** The pane's lines by state (Pipeline.dc.html `lines()`), from the API pane. The API keeps the terminal's text
 * (core.stage_view); runs of two or more spaces separate a line's parts. */
import type { Pane } from '../api/types';
import { runCopy } from '../copy/run';

export type LineTone = 'text' | 'muted' | 'dim' | 'ice' | 'teal' | 'amber' | 'coral';
export interface Line { group: string; mark: string; text: string; right: string; tone: LineTone; markTone: LineTone }

export function splitLine(line: string): { text: string; rest: string[] } {
  const [text = '', ...rest] = line.trim().split(/\s{2,}/);
  return { text, rest };
}
export const squash = (line: string): string => line.trim().split(/\s{2,}/).join(' · ');

const STATE_TONE: Record<string, LineTone> = { OK: 'teal', WARN: 'amber', CRITICAL: 'coral', FAILED: 'coral', RUNNING: 'ice' };
const MARKS: Record<string, [string, LineTone]> = {
  ok: ['ok', 'teal'], warn: ['!', 'amber'], critical: ['!', 'coral'], failed: ['x', 'coral'], skipped: ['-', 'dim'],
  pending: ['..', 'dim'], 'not run': ['..', 'dim'],
};

const line = (group: string, text: string, right = '', tone: LineTone = 'text', mark = '', markTone: LineTone = tone): Line =>
  ({ group, mark, text, right, tone, markTone });

/** The short right-hand fact of a file line: its size, not its hash or producer. */
function fact(rest: string[]): string {
  const first = rest[0] ?? '';
  return first.startsWith('sha256') || first.startsWith('from ') ? '' : first;
}

export function stepLines(pane: Pane, withDetail: boolean): Line[] {
  const runningAt = pane.state === 'RUNNING' ? pane.steps.findIndex((s) => s.status === 'pending') : -1;
  return pane.steps.map((s, i) => {
    if (i === runningAt) return line('STEPS', s.name, runCopy.lines.running, 'text', '>>', 'ice');
    const [mark, markTone] = MARKS[s.status] ?? ['ok', 'teal'];
    const done = s.status !== 'pending' && s.status !== 'not run';
    return line('STEPS', s.name, withDetail && done ? squash(s.detail) : '', done ? 'text' : 'dim', mark, markTone);
  });
}

const inputs = (pane: Pane, n: number, tone: LineTone) =>
  pane.inputs.slice(0, n).map((i) => {
    const { text, rest } = splitLine(i);
    return line('INPUT', text, fact(rest), tone);
  });
const outputs = (pane: Pane, n: number, tone: LineTone) =>
  pane.outputs.slice(0, n).map((o) => {
    const { text, rest } = splitLine(o);
    return line('OUTPUT', text.replace(`${pane.name}/`, ''), fact(rest), tone);
  });

export function paneLines(pane: Pane): Line[] {
  switch (pane.state) {
    case 'BLOCKED':
      return [line('', runCopy.lines.blocked(pane.blocked_by), '', 'dim')];
    case 'NOT IN RUN':
      return [line('', runCopy.lines.notInRun, '', 'dim')];
    case 'WAITING':
      return [
        ...pane.will_read.map((r) => line('WILL READ', r, '', 'dim')),
        ...pane.will_write.slice(0, 4).map((w) => line('WILL WRITE', w, '', 'dim')),
      ];
    case 'RUNNING':
      // a stage's inputs are recorded when it finishes; until then the pane names what its contract reads
      return [
        ...(pane.inputs.length ? inputs(pane, 2, 'text') : pane.will_read.slice(0, 2).map((r) => line('INPUT', r))),
        ...stepLines(pane, false),
      ];
    case 'FAILED':
      return [
        ...inputs(pane, 2, 'muted'),
        ...stepLines(pane, false),
        ...(pane.error ? [line('ERROR', pane.error, '', 'coral', 'x', 'coral')] : []),
        ...outputs(pane, 3, 'muted'),
      ];
    default: {
      const tone = STATE_TONE[pane.state] ?? 'text';
      return [
        ...inputs(pane, 2, 'muted'),
        ...pane.measures.slice(0, 5).map((m) => line('MEASURE', m.key.replaceAll('_', ' '), m.text)),
        ...pane.warnings.map((w) => line('WARN', w, '', tone, '!', tone)),
        ...outputs(pane, 3, 'muted'),
        ...pane.handoff.map((h) => line('NEXT', h, '', 'teal')),
      ];
    }
  }
}

/** The stage 7 bands as the manifest decision states them, e.g. "psi {'warning': 0.1, 'critical': 0.2}". */
export function parseBands(evidence: string | null): { warning: number; critical: number } | null {
  const w = evidence?.match(/warning'?:?\s*([\d.]+)/);
  const c = evidence?.match(/critical'?:?\s*([\d.]+)/);
  return w && c ? { warning: Number(w[1]), critical: Number(c[1]) } : null;
}

/** A manifest check beside its name: the value, and the expected value only when the manifest recorded one. */
export function checkText(check: { value: string | null; expected: string | null }): string {
  const value = check.value ?? '\u2014';
  return check.expected && check.expected !== '\u2014' ? `${value} (expected ${check.expected})` : value;
}
