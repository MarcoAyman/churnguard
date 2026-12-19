/** One terminal pane (Pipeline.dc.html): header with number, stage folder, duration and state chip, then the lines
 * of paneLines(). The whole pane is one button that pins the drawer. Lines added since the last render fade in
 * 120 ms apart (all of them when the state changed); the first render shows all lines at once. */
import { useEffect, useRef } from 'react';
import type { Pane as PaneBody } from '../../api/types';
import { runCopy } from '../../copy/run';
import { paneLines } from '../../model/paneLines';
import { family } from '../../model/stages';
import { MOTION } from '../../styles/tokens';
import { Chip } from '../Chip';
import css from './Pane.module.css';

/** Long paths break after a separator rather than mid-name. */
function breakable(text: string) {
  return text.split(/(?<=[/_.,])/).flatMap((part, i) => (i ? [<wbr key={i} />, part] : [part]));
}

export function Pane({ pane, selected, onPick, compact = false }: {
  pane: PaneBody; selected: boolean; onPick: (pane: PaneBody) => void; compact?: boolean;
}) {
  const lines = paneLines(pane);
  const seen = useRef<{ state: string; count: number } | null>(null);
  const prev = seen.current;
  const from = prev === null ? lines.length : prev.state === pane.state ? Math.min(prev.count, lines.length) : 0;
  useEffect(() => {
    seen.current = { state: pane.state, count: lines.length };
  });
  return (
    <article className={`${css.pane} ${css[pane.state.replaceAll(' ', '_')] ?? ''} ${compact ? css.compact : ''}`} data-selected={selected}
      data-testid="pane" data-stage={pane.name} data-state={pane.state}>
      <header className={css.head}>
        <span className={`${css.n} ${css[family(pane.number)]}`}>{pane.number}</span>
        <span className={css.dir}>{pane.name}</span>
        {pane.duration_text && pane.state !== 'RUNNING' && <span className={css.dur}>{pane.duration_text}</span>}
        <Chip word={pane.state} live={pane.state === 'RUNNING'} />
      </header>
      <ol className={css.lines}>
        {lines.map((l, i) => (
          <li key={`${l.group}-${i}-${l.text}`} className={css.line}
            style={i >= from ? { animation: `cg-line ${MOTION.lineStaggerMs}ms ease-out both`, animationDelay: `${(i - from) * MOTION.lineStaggerMs}ms` } : undefined}>
            <span className={css.group}>{lines[i - 1]?.group === l.group ? '' : l.group}</span>
            <span className={`${css.mark} ${css[`t-${l.markTone}`]}`}>{l.mark}</span>
            <span className={`${css.text} ${css[`t-${l.tone}`]} ${l.group === 'NEXT' ? css.clamp : ''}`}>{breakable(l.text)}</span>
            {l.right && <span className={css.right}>{l.right}</span>}
          </li>
        ))}
      </ol>
      <button type="button" className={css.hit} aria-pressed={selected} aria-label={runCopy.pane(pane.name, pane.state)}
        onClick={() => onPick(pane)} />
    </article>
  );
}
