// web/src/model/runState.ts
/** One reducer for both feeds (spec section 9): a poll result replaces the state, a replay frame replaces one pane. */
import type { Pane, ReplayBody, ReplayFrame, RunDetail, RunStatus } from '../api/types';

export interface RunView {
  runId: string | null;
  status: RunStatus | null;
  stages: Pane[];
  labels: Pane[] | null;
  detail: RunDetail | null;
  replay: { at: number; total: number } | null;
}
export type RunAction =
  | { type: 'detail'; detail: RunDetail }
  | { type: 'replay-start'; body: ReplayBody }
  | { type: 'frame'; frame: ReplayFrame }
  | { type: 'replay-end'; body: ReplayBody }
  | { type: 'clear' };

export const EMPTY_RUN: RunView = { runId: null, status: null, stages: [], labels: null, detail: null, replay: null };

const put = (panes: Pane[], pane: Pane): Pane[] => panes.map((p) => (p.name === pane.name ? pane : p));
export const finalPanes = (body: ReplayBody): Pane[] => body.frames.reduce((acc, f) => put(acc, f.pane), body.initial);

export function runReducer(state: RunView, action: RunAction): RunView {
  switch (action.type) {
    case 'detail':
      return {
        runId: action.detail.run.run_id, status: action.detail.status, stages: action.detail.stages,
        labels: action.detail.labels, detail: action.detail, replay: null,
      };
    case 'replay-start':
      return { ...state, runId: action.body.run_id, status: 'running', stages: action.body.initial, labels: null, replay: { at: 0, total: action.body.frames.length } };
    case 'frame':
      return state.replay ? { ...state, stages: put(state.stages, action.frame.pane), replay: { ...state.replay, at: state.replay.at + 1 } } : state;
    case 'replay-end':
      return { ...state, runId: action.body.run_id, status: action.body.final_status, stages: finalPanes(action.body), labels: action.body.labels, replay: null };
    case 'clear':
      return EMPTY_RUN;
  }
}
