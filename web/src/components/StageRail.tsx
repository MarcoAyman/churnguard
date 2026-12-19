import { useEffect, useRef } from 'react';
import { useScrollCue } from '../app/useScrollCue';
import { copy } from '../copy';
import { STAGES, family } from '../model/stages';
import css from './StageRail.module.css';

/** The banner's nine-dot line under the top bar; `lit` are the stages this page is about. */
export function StageRail({ lit }: { lit: number[] }) {
  const box = useRef<HTMLDivElement>(null);
  const cue = useScrollCue(box);
  // On a narrow screen the rail scrolls inside its box: bring the first lit stage into view (a page about stages 6 and 8
  // would otherwise open on stages 0 to 3).
  useEffect(() => {
    const el = box.current;
    const first = el?.querySelector<HTMLElement>('[data-lit="true"]');
    if (!el || !first) return;
    el.scrollLeft = lit.length < STAGES.length ? Math.max(0, first.offsetLeft - 16) : 0;
  }, [lit]);
  return (
    <div className={css.scroll} data-testid="stage-rail" ref={box} data-more-right={cue.right || undefined} data-more-left={cue.left || undefined}>
      <ol className={css.rail} aria-label={copy.a11y.rail}>
        {STAGES.map((s) => {
          const on = lit.includes(s.n);
          return (
            <li key={s.n} className={css.stop} data-lit={on}>
              <span className={`${css.dot} ${css[family(s.n)]}`} data-on={on} aria-hidden="true" />
              <span className={css.label}>
                {s.n} {s.short}
                {on && lit.length < STAGES.length && <span className="sr-only"> ({copy.a11y.lit})</span>}
              </span>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
