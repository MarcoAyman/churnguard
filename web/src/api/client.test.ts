import { describe, expect, it } from 'vitest';
import { ApiError, detectMode, makeClient, type Fetch } from './client';

type Reply = { status?: number; body?: unknown; type?: string };
function fake(routes: Record<string, Reply>): Fetch & { calls: { url: string; init?: RequestInit }[] } {
  const calls: { url: string; init?: RequestInit }[] = [];
  const f = (async (url: string, init?: RequestInit) => {
    calls.push({ url, init });
    const r = routes[url];
    if (!r) return new Response('<!doctype html>', { status: 200, headers: { 'content-type': 'text/html' } });
    const text = typeof r.body === 'string' ? r.body : JSON.stringify(r.body ?? {});
    return new Response(text, { status: r.status ?? 200, headers: { 'content-type': r.type ?? 'application/json' } });
  }) as Fetch & { calls: typeof calls };
  f.calls = calls;
  return f;
}
const META = { format: 'churnguard.console-snapshot/1', snapshot_of: '2026-12-18T16:21:30+00:00', code_version: 'fe87215', model_version: 'v3.0.1', project_run_id: 't1', runs: ['t1'], lineage_ids: [7] };
const HEALTH = { ok: true, version: '3.0.0', database: 'ok', model: { version: 'v3.0.1', threshold: 0.38, medium_floor: 0.23 } };

describe('detectMode', () => {
  it('is live when /api/health answers {ok: true} as JSON', async () => {
    const mode = await detectMode(fake({ '/api/health': { body: HEALTH } }), './', '127.0.0.1:8000');
    expect(mode).toEqual({ kind: 'live', host: '127.0.0.1:8000', health: HEALTH });
  });
  it('is snapshot when a static host answers index.html', async () => {
    const mode = await detectMode(fake({ './data/meta.json': { body: META } }), './', 'x.vercel.app');
    expect(mode).toEqual({ kind: 'snapshot', meta: META });
  });
  it('is snapshot when nothing answers /api/health', async () => {
    const f = (async (url: string) => {
      if (url === '/api/health') throw new TypeError('fetch failed');
      return new Response(JSON.stringify(META), { headers: { 'content-type': 'application/json' } });
    }) as Fetch;
    expect((await detectMode(f, './', 'h')).kind).toBe('snapshot');
  });
});

describe('live client', () => {
  const live = { kind: 'live' as const, host: 'h', health: HEALTH as never };
  it('reads the /api routes and encodes ids', async () => {
    const f = fake({ '/api/runs/a%2Fb': { body: { stages: [] } }, '/api/db/predictions?limit=5&run=r1': { body: { rows: [] } } });
    const c = makeClient(live, f, './');
    await c.run('a/b');
    await c.dbRows('predictions', 5, 'r1');
    expect(f.calls.map((x) => x.url)).toEqual(['/api/runs/a%2Fb', '/api/db/predictions?limit=5&run=r1']);
  });
  it('throws ApiError with the server detail', async () => {
    const c = makeClient(live, fake({ '/api/overview': { status: 503, body: { detail: 'database: DatabaseUnavailable' } } }), './');
    await expect(c.overview()).rejects.toEqual(new ApiError(503, '/api/overview', 'database: DatabaseUnavailable'));
  });
  it('posts a run as JSON and maps 409 to its detail', async () => {
    const f = fake({ '/api/run': { status: 409, body: { detail: 'a run is already requested' } } });
    const c = makeClient(live, f, './');
    const req = { kind: 'project', tune: false, scenario: 'steady', pace_seconds: 2 };
    expect(await c.submitRun(req)).toEqual({ ok: false, status: 409, detail: 'a run is already requested' });
    expect(f.calls[0].init?.method).toBe('POST');
    expect(new Headers(f.calls[0].init?.headers).get('content-type')).toBe('application/json');
    expect(f.calls[0].init?.body).toBe(JSON.stringify(req));
  });
  it('maps a 404 lineage to null', async () => {
    const c = makeClient(live, fake({ '/api/lineage/9': { status: 404, body: { detail: 'no prediction 9' } } }), './');
    expect(await c.lineage(9)).toBeNull();
  });
});

describe('snapshot client', () => {
  const snap = { kind: 'snapshot' as const, meta: META };
  it('reads data/ files and never writes', async () => {
    const f = fake({ './data/runs/t1.json': { body: { stages: [] } }, './data/replay/t1.json': { body: { frames: [] } } });
    const c = makeClient(snap, f, './');
    await c.run('t1');
    await c.replay('t1');
    expect(await c.requests()).toBeNull();
    expect(await c.dbRows('predictions', 5, null)).toBeNull();
    expect(await c.submitRun({ kind: 'project', tune: false, scenario: 'steady', pace_seconds: 0 })).toEqual({ ok: false, status: 0, detail: '' });
    expect(f.calls.map((x) => x.url)).toEqual(['./data/runs/t1.json', './data/replay/t1.json']);
  });
  it('fetches lineage only for exported ids', async () => {
    const f = fake({ './data/lineage/7.json': { body: { prediction_id: 7 } } });
    const c = makeClient(snap, f, './');
    expect(await c.lineage(8)).toBeNull();
    expect(await c.lineage(7)).toEqual({ prediction_id: 7 });
    expect(f.calls.map((x) => x.url)).toEqual(['./data/lineage/7.json']);
  });
});
