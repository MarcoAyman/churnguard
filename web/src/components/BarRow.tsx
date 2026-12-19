import type { ReactNode } from 'react';
import { barShare } from '../model/charts';
import css from './BarRow.module.css';

/** One labelled bar that grows from 0 once (400 ms); the value is always printed beside it. Optional dashed
 * reference lines (bands, rules) are drawn at their share of the track; a toned mark is a solid band line.
 * `valueWidth` gives the value column a minimum width, so the tracks of a list of rows line up. */
export function BarRow({ label, value, max, text, tone = 'ice', marks = [], note, title, valueWidth }: {
  label: ReactNode; value: number; max: number; text: string; tone?: 'ice' | 'teal' | 'amber' | 'coral';
  marks?: { at: number; label: string; tone?: 'amber' | 'coral' }[]; note?: ReactNode; title?: string; valueWidth?: string;
}) {
  return (
    <div className={css.row} title={title}>
      <span className={css.label}>{label}</span>
      <span className={css.track} aria-hidden="true">
        <span className={`${css.bar} ${css[tone]}`} style={{ width: `${barShare(value, max) * 100}%` }} />
        {marks.map((m) => <span key={m.label} className={m.tone ? `${css.mark} ${css[`m-${m.tone}`]}` : css.mark} style={{ left: `${Math.min(1, m.at / max) * 100}%` }} title={m.label} />)}
      </span>
      <span className={css.value} style={valueWidth ? { minWidth: valueWidth } : undefined}>{text}</span>
      {note && <span className={css.note}>{note}</span>}
    </div>
  );
}
