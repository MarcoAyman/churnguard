/** Live polling (spec section 9): GET /api/runs/{id} and /api/requests every 1.5 s while the run runs or a request
 * is pending; after Run project, GET /api/runs until the new run appears. */

import type { Client } from './client';
import type { RequestsBody, RunDetail, RunsBody } from './types';

export const POLL_MS = 1500;
export interface PollOptions { intervalMs?: number; signal?: AbortSignal; sleep?: (ms: number) => Promise<void>; maxIdleTicks?: number }

const wait = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

function stopIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) throw new DOMException('polling stopped', 'AbortError');
}

export async function pollRun(
  client: Pick<Client, 'run' | 'requests'>,
  runId: string,
  onUpdate: (detail: RunDetail, requests: RequestsBody | null) => void,
  options: PollOptions = {},
): Promise<RunDetail> {
  const { intervalMs = POLL_MS, signal, sleep = wait } = options;
  for (;;) {
    stopIfAborted(signal);
    const detail = await client.run(runId);
    const requests = await client.requests();
    stopIfAborted(signal);
    onUpdate(detail, requests);
    if (detail.status !== 'running' && (requests?.pending_age_seconds ?? null) === null) return detail;
    await sleep(intervalMs);
  }
}

export function newRunId(body: RunsBody, known: ReadonlySet<string>): string | null {
  if (body.running && !known.has(body.running)) return body.running;
  return body.runs.find((r) => !known.has(r.run_id))?.run_id ?? null;
}

/** The id of the run the watcher started for our request; null when the request vanished and no run appeared
 * (the watcher refused it: see landing/rejected/). */
export async function waitForRun(
  client: Pick<Client, 'runs' | 'requests'>,
  known: ReadonlySet<string>,
  onTick: (runs: RunsBody, requests: RequestsBody | null) => void,
  options: PollOptions = {},
): Promise<string | null> {
  const { intervalMs = POLL_MS, signal, sleep = wait, maxIdleTicks = 4 } = options;
  let idle = 0;
  for (;;) {
    stopIfAborted(signal);
    const runs = await client.runs();
    const requests = await client.requests();
    stopIfAborted(signal);
    onTick(runs, requests);
    const fresh = newRunId(runs, known);
    if (fresh) return fresh;
    idle = (requests?.pending_age_seconds ?? null) === null ? idle + 1 : 0;
    if (idle >= maxIdleTicks) return null;
    await sleep(intervalMs);
  }
}
