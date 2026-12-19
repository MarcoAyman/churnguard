// web/src/model/notice.ts
import { runCopy } from '../copy/run';
import { FINISHED } from './follow';
import type { RunView } from './runState';

/** dashboard/logic.request_notice: what the page says while landing/requests/pending.json waits. */
export function requestNotice(pendingAge: number | null, running: boolean, timeoutSeconds: number): string | null {
  if (pendingAge === null) return null;
  if (pendingAge <= timeoutSeconds) return runCopy.notices.requested;
  return running ? runCopy.notices.queued : runCopy.notices.watcher;
}

export interface StatusLine { word: 'RUNNING' | 'FAILED' | 'COMPLETED'; where: string }

export function statusLine(view: RunView): StatusLine | null {
  if (!view.runId || !view.status) return null;
  if (view.status === 'running') {
    const at = view.stages.find((p) => p.state === 'RUNNING') ?? view.stages.find((p) => p.state === 'WAITING');
    return { word: 'RUNNING', where: at ? runCopy.status.at(at.name) : '' };
  }
  if (view.status === 'failed') {
    const f = view.detail?.failed;
    return { word: 'FAILED', where: f ? runCopy.status.failed(f.stage, f.step, f.message) : '' };
  }
  const last = [...view.stages].reverse().find((p) => FINISHED.includes(p.state));
  const step = last?.steps.at(-1);
  return { word: 'COMPLETED', where: step?.detail ? step.detail.replace(/\s+/g, ' ').trim() : '' };
}
