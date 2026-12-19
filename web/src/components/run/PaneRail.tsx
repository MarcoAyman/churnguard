/** The state rail (Pipeline run design): one segment per pane, its track in the pane's state colour (filling in 200 ms
 * when a stage ends), with the stage number and short name. */
import type { Pane } from '../../api/types';
import { runCopy } from '../../copy/run';
import { STAGES } from '../../model/stages';
import { toneOf } from '../../model/status';
import css from './Pane.module.css';
import rail from './PaneRail.module.css';

export function PaneRail({ panes }: { panes: Pane[] }) {
  return (
    <ol className={rail.rail} aria-label={runCopy.rail} style={{ ['--n' as string]: Math.max(panes.length, 1) }}>
      {panes.map((p) => (
        <li key={`${p.run_id}/${p.name}`} className={`${rail.seg} ${rail[`s-${p.state === 'WAITING' ? 'line' : toneOf(p.state)}`]}`}>
          <span className={rail.track} aria-hidden="true" />
          <span className={p.state === 'WAITING' ? `${rail.label} ${css['t-dim']}` : rail.label}>
            {p.number} {STAGES[p.number]?.short}<span className="sr-only">: {p.state}</span>
          </span>
        </li>
      ))}
    </ol>
  );
}
