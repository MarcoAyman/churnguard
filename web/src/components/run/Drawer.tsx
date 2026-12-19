/** The stage drawer (lower half of the Pipeline run design): header, warnings, three columns (input | what it did and
 * measured | output with next: lines), then the verified preview of the primary output and, for stage 7, the PSI
 * bars. A pane that has not finished shows its contract or its live steps from the pane itself. */
import { useEffect, useRef } from 'react';
import type { Drawer as DrawerBody, Pane } from '../../api/types';
import { runCopy } from '../../copy/run';
import { fmtDec } from '../../model/format';
import { FINISHED } from '../../model/follow';
import { checkText, parseBands, splitLine, squash, stepLines, type LineTone } from '../../model/paneLines';
import { family } from '../../model/stages';
import { toneOf } from '../../model/status';
import { BarRow } from '../BarRow';
import { breakable } from '../breakable';
import { Chip } from '../Chip';
import css from './Drawer.module.css';
import { Preview } from './Preview';

/** `below`: the detail is a sentence (a step's result, an input's hash and producer), so it sits on its own line,
 * left-aligned under the text, instead of right-aligned and ragged when it wraps. */
interface Item { text: string; right?: string; tone?: LineTone; mark?: string; markTone?: LineTone; below?: boolean }

function Rows({ items }: { items: Item[] }) {
  const marks = items.some((r) => r.mark);
  return (
    <ul className={css.rows} data-marks={marks || undefined}>
      {items.map((r, i) => (
        <li key={`${i}-${r.text}`}>
          {marks && <span className={`${css.mark} ${r.markTone ? css[`t-${r.markTone}`] : ''}`}>{r.mark}</span>}
          <span className={`${css.text} ${r.tone ? css[`t-${r.tone}`] : ''}`}>{breakable(r.text)}</span>
          {r.right && <span className={r.below ? css.detail : css.right}>{breakable(r.right)}</span>}
        </li>
      ))}
    </ul>
  );
}

const fileRow = (line: string, stage: string, tone?: LineTone, below = false): Item => {
  const { text, rest } = splitLine(line);
  return { text: text.replace(`${stage}/`, ''), right: rest.join(' · '), tone, below };
};

export function Drawer({ pane, drawer, live, replaying, pinned }: {
  pane: Pane; drawer: DrawerBody | null; live: boolean; replaying: boolean; pinned: boolean;
}) {
  const d = runCopy.drawer;
  const ref = useRef<HTMLElement>(null);
  const key = `${pane.run_id}/${pane.name}`;
  useEffect(() => {
    if (pinned) ref.current?.focus({ preventScroll: false });
  }, [pinned, key]);
  const finished = FINISHED.includes(pane.state) || pane.state === 'FAILED';
  const waiting = pane.state === 'WAITING';
  const quiet = waiting || pane.state === 'RUNNING';
  const changed = drawer?.changed ?? [];
  const note = waiting
    ? d.contract
    : pane.state === 'RUNNING'
      ? replaying ? d.replaying : live ? d.live : ''
      : finished && pane.duration_text
        ? changed.length ? d.finishedChanged(pane.duration_text, changed.length) : d.finished(pane.duration_text)
        : '';
  const steps: Item[] = stepLines(pane, true).map((l) => ({ text: l.text, right: l.right, mark: l.mark, markTone: l.markTone, tone: l.tone === 'dim' ? 'dim' : undefined, below: true }));
  const tone = toneOf(pane.state);
  const bands = parseBands(drawer?.drift?.bands ?? null);
  const max = Math.max(0.5, ...(drawer?.drift?.rows.map((r) => r.psi) ?? [0]));
  return (
    <section ref={ref} tabIndex={-1} className={css.drawer} aria-label={d.label(pane.name)} data-testid="drawer" data-stage={pane.name}>
      <header className={css.head}>
        <span className={`${css.n} ${css[`bg-${family(pane.number)}`]}`}>{pane.number}</span>
        <h2 className={css.title}>{pane.name}</h2>
        <Chip word={pane.state} live={pane.state === 'RUNNING'} />
        {note && <span className={css.note}>{note}</span>}
      </header>
      {!quiet && pane.warnings.map((w) => <p key={w} className={`${css.banner} ${css[`b-${tone}`]}`}>! {w}</p>)}
      {pane.error && <p className={`${css.banner} ${css['b-coral']}`}>x {pane.error}</p>}
      <div className={css.cols}>
        <div className={css.col}>
          <h3 className={css.colTitle}>{d.input}</h3>
          <Rows items={(waiting ? pane.will_read : pane.inputs).map((i) => fileRow(i, pane.name, waiting ? 'dim' : undefined, true))} />
        </div>
        <div className={css.col}>
          <h3 className={css.colTitle}>{d.did}</h3>
          {steps.length > 0 && <><h4 className={css.sub}>{d.steps}</h4><Rows items={steps} /></>}
          {!quiet && pane.measures.length > 0 && (
            <><h4 className={css.sub}>{d.measures}</h4><Rows items={pane.measures.map((m) => ({ text: m.key.replaceAll('_', ' '), right: m.text }))} /></>
          )}
          {!quiet && pane.decisions.length > 0 && <><h4 className={css.sub}>{d.decisions}</h4><Rows items={pane.decisions.map((x) => ({ text: x }))} /></>}
          {drawer && drawer.checks.length > 0 && (
            <><h4 className={css.sub}>{d.checks}</h4><Rows items={drawer.checks.map((c) => ({
              text: c.name, right: checkText(c), mark: c.status === 'pass' ? 'ok' : '!', markTone: c.status === 'pass' ? 'teal' : 'amber',
            }))} /></>
          )}
        </div>
        <div className={css.col}>
          <h3 className={css.colTitle}>{d.output}</h3>
          <Rows items={(waiting ? pane.will_write : pane.outputs).map((o) => fileRow(o, pane.name, quiet ? 'dim' : undefined))} />
          {pane.handoff.map((h) => <p key={h} className={css.next}>{d.next} {breakable(squash(h))}</p>)}
        </div>
      </div>
      {changed.length > 0 && (
        <div className={css.changed}><p>{d.changedList}</p><ul>{changed.map((c) => <li key={c} className="mono">{breakable(c)}</li>)}</ul></div>
      )}
      {drawer?.preview && <Preview preview={drawer.preview} />}
      {drawer?.drift && (
        <div className={css.drift}>
          <div className={css.driftHead}>
            <h3 className={css.colTitle}>{d.drift}</h3>
            {bands && (
              <span className={css.legend}>
                <span><i className={`${css.tick} ${css.tickAmber}`} aria-hidden="true" />{d.band('warning', bands.warning)}</span>
                <span><i className={`${css.tick} ${css.tickCoral}`} aria-hidden="true" />{d.band('critical', bands.critical)}</span>
              </span>
            )}
          </div>
          {drawer.drift.rows.map((r) => (
            <BarRow key={r.feature} label={r.feature} value={r.psi} max={max} text={fmtDec(r.psi, 4)}
              tone={r.status === 'critical' ? 'coral' : r.status === 'warning' ? 'amber' : 'ice'}
              marks={bands ? [{ at: bands.warning, label: d.band('warning', bands.warning), tone: 'amber' }, { at: bands.critical, label: d.band('critical', bands.critical), tone: 'coral' }] : []} />
          ))}
        </div>
      )}
    </section>
  );
}
