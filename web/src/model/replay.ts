// web/src/model/replay.ts
import type { ReplayFrame } from '../api/types';

export const STAGE_EDGE_MS = 400;

/** Milliseconds to wait before each frame: the pace (seconds per step) before a step, a short edge before a stage
 * start, a stage end or a settle frame. */
export const replayDelays = (frames: ReplayFrame[], paceSeconds: number): number[] =>
  frames.map((f) => (f.event?.kind === 'step' ? paceSeconds * 1000 : STAGE_EDGE_MS));

/** Pace 0 and reduced motion jump straight to the finished run. */
export const replayInstant = (paceSeconds: number, reducedMotion: boolean): boolean => paceSeconds === 0 || reducedMotion;
