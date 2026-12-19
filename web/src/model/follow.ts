/** Which pane the drawer shows: the pinned one (route), else the follow rule: the running or failed stage, else the
 * next waiting stage after a finished one, else the last finished stage. */
import type { Pane } from '../api/types';
import type { Pin } from './route';

export const FINISHED = ['OK', 'WARN', 'CRITICAL'];

export function followStage(panes: Pane[]): Pane | null {
  for (const state of ['RUNNING', 'FAILED']) {
    const hit = panes.find((p) => p.state === state);
    if (hit) return hit;
  }
  const done = panes.filter((p) => FINISHED.includes(p.state));
  const waiting = panes.filter((p) => p.state === 'WAITING');
  if (waiting.length && done.length) return waiting[0];
  return done.at(-1) ?? panes[0] ?? null;
}

export interface Picked { pane: Pane; strip: 'stages' | 'labels' }

export function pickDrawer(stages: Pane[], labels: Pane[] | null, pin: Pin | null): Picked | null {
  if (pin) {
    const match = (p: Pane) => p.name === pin.stage && (p.run_id ?? '-') === pin.runId;
    const s = stages.find(match);
    if (s) return { pane: s, strip: 'stages' };
    const l = labels?.find(match);
    if (l) return { pane: l, strip: 'labels' };
  }
  const followed = followStage(stages);
  return followed ? { pane: followed, strip: 'stages' } : null;
}

export const pinOf = (pane: Pane): Pin => ({ runId: pane.run_id ?? '-', stage: pane.name });
export const drawerKey = (pane: Pane): string => `${pane.run_id}/${pane.name}`;
