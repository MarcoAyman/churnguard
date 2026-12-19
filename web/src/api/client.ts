/** The console's one data client (spec section 9). Live mode talks to /api; snapshot mode reads the same bodies
 * from data/ (written by `make export`). The mode is picked once, from GET /api/health. */

import type {
  CohortsBody, DbRowsBody, DbSchemaBody, EdaBody, HealthBody, LineageRow, MetaBody, ModelBody, MonitoringBody,
  OverviewBody, ReplayBody, RequestsBody, RiskBody, RunDetail, RunRequest, RunsBody, TrainingBody, TrendBody,
} from './types';

export type Fetch = (url: string, init?: RequestInit) => Promise<Response>;
export type Mode = { kind: 'live'; host: string; health: HealthBody } | { kind: 'snapshot'; meta: MetaBody };
export type SubmitResult = { ok: true } | { ok: false; status: number; detail: string };

export interface Client {
  readonly mode: Mode;
  overview(): Promise<OverviewBody>;
  runs(): Promise<RunsBody>;
  run(id: string): Promise<RunDetail>;
  replay(id: string): Promise<ReplayBody>;
  training(): Promise<TrainingBody | null>;
  eda(): Promise<EdaBody | null>;
  model(): Promise<ModelBody>;
  risk(): Promise<RiskBody | null>;
  trend(): Promise<TrendBody>;
  monitoring(): Promise<MonitoringBody | null>;
  cohorts(): Promise<CohortsBody>;
  dbSchema(): Promise<DbSchemaBody>;
  dbRows(object: string, limit: number, run: string | null): Promise<DbRowsBody | null>;
  lineage(predictionId: number): Promise<LineageRow | null>;
  requests(): Promise<RequestsBody | null>;
  submitRun(request: RunRequest): Promise<SubmitResult>;
}

export class ApiError extends Error {
  readonly status: number;
  readonly url: string;
  readonly detail: string;
  constructor(status: number, url: string, detail = '') {
    super(detail || `${url} answered ${status}`);
    this.name = 'ApiError';
    this.status = status;
    this.url = url;
    this.detail = detail;
  }
}

const ACCEPT = { Accept: 'application/json' };
const isJson = (res: Response) => (res.headers.get('content-type') ?? '').includes('application/json');

async function detailOf(res: Response): Promise<string> {
  const body = (await res.json().catch(() => ({}))) as { detail?: unknown };
  return typeof body.detail === 'string' ? body.detail : '';
}

async function getJson<T>(f: Fetch, url: string): Promise<T> {
  const res = await f(url, { headers: ACCEPT });
  if (!res.ok) throw new ApiError(res.status, url, await detailOf(res));
  return (await res.json()) as T;
}

async function getJsonOrNull<T>(f: Fetch, url: string): Promise<T | null> {
  const res = await f(url, { headers: ACCEPT });
  if (res.status === 404) return null;
  if (!res.ok) throw new ApiError(res.status, url, await detailOf(res));
  return isJson(res) ? ((await res.json()) as T) : null;
}

/** Live when GET /api/health answers {"ok": true} as JSON. Anything else (no server, or a static host that serves
 * index.html for every path) means snapshot mode, described by data/meta.json. */
export async function detectMode(f: Fetch, base: string, host: string): Promise<Mode> {
  try {
    // '*/*' lets a static host that falls back to index.html answer 200 with HTML (read as snapshot below) rather
    // than 404, which the browser would log as a console error.
    const res = await f('/api/health', { headers: { Accept: 'application/json, */*;q=0.1' } });
    if (res.ok && isJson(res)) {
      const body = (await res.json()) as HealthBody;
      if (body.ok === true) return { kind: 'live', host, health: body };
    }
  } catch {
    // no server answered: snapshot mode
  }
  return { kind: 'snapshot', meta: await getJson<MetaBody>(f, `${base}data/meta.json`) };
}

export function makeClient(mode: Mode, f: Fetch, base: string): Client {
  if (mode.kind === 'live') {
    return {
      mode,
      overview: () => getJson(f, '/api/overview'),
      runs: () => getJson(f, '/api/runs'),
      run: (id) => getJson(f, `/api/runs/${encodeURIComponent(id)}`),
      replay: (id) => getJson(f, `/api/runs/${encodeURIComponent(id)}/replay`),
      training: () => getJson(f, '/api/training'),
      eda: () => getJson(f, '/api/eda'),
      model: () => getJson(f, '/api/model'),
      risk: () => getJson(f, '/api/risk'),
      trend: () => getJson(f, '/api/trend'),
      monitoring: () => getJson(f, '/api/monitoring'),
      cohorts: () => getJson(f, '/api/cohorts'),
      dbSchema: () => getJson(f, '/api/db/schema'),
      dbRows: (object, limit, run) =>
        getJson(f, `/api/db/${encodeURIComponent(object)}?limit=${limit}${run ? `&run=${encodeURIComponent(run)}` : ''}`),
      lineage: (id) => getJsonOrNull(f, `/api/lineage/${id}`),
      requests: () => getJson(f, '/api/requests'),
      submitRun: async (request) => {
        const res = await f('/api/run', {
          method: 'POST',
          headers: { ...ACCEPT, 'Content-Type': 'application/json' },
          body: JSON.stringify(request),
        });
        if (res.status === 202) return { ok: true };
        return { ok: false, status: res.status, detail: await detailOf(res) };
      },
    };
  }
  const data = (path: string) => `${base}data/${path}`;
  const lineageIds = new Set(mode.meta.lineage_ids);
  return {
    mode,
    overview: () => getJson(f, data('overview.json')),
    runs: () => getJson(f, data('runs.json')),
    run: (id) => getJson(f, data(`runs/${encodeURIComponent(id)}.json`)),
    replay: (id) => getJson(f, data(`replay/${encodeURIComponent(id)}.json`)),
    training: () => getJson(f, data('training.json')),
    eda: () => getJson(f, data('eda.json')),
    model: () => getJson(f, data('model.json')),
    risk: () => getJson(f, data('risk.json')),
    trend: () => getJson(f, data('trend.json')),
    monitoring: () => getJson(f, data('monitoring.json')),
    cohorts: () => getJson(f, data('cohorts.json')),
    dbSchema: () => getJson(f, data('db/schema.json')),
    dbRows: async () => null,
    lineage: async (id) => (lineageIds.has(id) ? getJsonOrNull(f, data(`lineage/${id}.json`)) : null),
    requests: async () => null,
    submitRun: async () => ({ ok: false, status: 0, detail: '' }),
  };
}

export async function connect(
  f: Fetch = (url, init) => fetch(url, init),
  base: string = import.meta.env.BASE_URL,
  host: string = window.location.host,
): Promise<Client> {
  return makeClient(await detectMode(f, base, host), f, base);
}
