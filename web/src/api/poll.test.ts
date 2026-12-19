import { describe, expect, it } from 'vitest';
import { newRunId, pollRun, waitForRun } from './poll';
import type { RequestsBody, RunDetail, RunsBody } from './types';

const detail = (status: RunDetail['status']) => ({ status }) as RunDetail;
const req = (age: number | null) => ({ pending_age_seconds: age }) as RequestsBody;
const runs = (ids: string[], running: string | null = null) =>
  ({ runs: ids.map((run_id) => ({ run_id })), running, latest_project: null, default: null }) as unknown as RunsBody;
const noSleep = async () => {};

describe('pollRun', () => {
  it('polls while the run is running or a request is pending, then stops', async () => {
    const seq = [[detail('running'), req(null)], [detail('completed'), req(3)], [detail('completed'), req(null)]] as const;
    let i = 0;
    const seen: string[] = [];
    const client = { run: async () => seq[i][0], requests: async () => seq[i++][1] };
    const last = await pollRun(client, 'r1', (d, r) => seen.push(`${d.status}:${r?.pending_age_seconds}`), { sleep: noSleep });
    expect(seen).toEqual(['running:null', 'completed:3', 'completed:null']);
    expect(last.status).toBe('completed');
  });
  it('stops at once when aborted', async () => {
    const ctrl = new AbortController();
    ctrl.abort();
    const client = { run: async () => detail('running'), requests: async () => req(null) };
    await expect(pollRun(client, 'r1', () => {}, { signal: ctrl.signal, sleep: noSleep })).rejects.toThrow('polling stopped');
  });
});

describe('waitForRun', () => {
  it('returns the first run id the page did not know', async () => {
    const seq = [runs(['old']), runs(['new', 'old'], 'new')];
    let i = 0;
    const client = { runs: async () => seq[i++], requests: async () => req(1) };
    expect(await waitForRun(client, new Set(['old']), () => {}, { sleep: noSleep })).toBe('new');
  });
  it('gives up when the request is gone and no run appeared', async () => {
    const client = { runs: async () => runs(['old']), requests: async () => req(null) };
    expect(await waitForRun(client, new Set(['old']), () => {}, { sleep: noSleep, maxIdleTicks: 3 })).toBeNull();
  });
  it('newRunId prefers the running run', () => {
    expect(newRunId(runs(['b', 'a'], 'b'), new Set(['a']))).toBe('b');
    expect(newRunId(runs(['a']), new Set(['a']))).toBeNull();
  });
});
