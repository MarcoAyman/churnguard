/** Live mode in Playwright: /api/health answers JSON, so the static build thinks a backend is there; every /api
 * route answers from the committed snapshot unless a test overrides it. */
import type { Page, Route } from '@playwright/test';
import { data } from './support';

export type Handler = (route: Route, url: URL) => Promise<void> | void;
export const json = (route: Route, body: unknown, status = 200) =>
  route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(body) });

const meta = data<{ model_version: string; runs: string[]; project_run_id: string }>('meta.json');
export const HEALTH = { ok: true, version: 'test', database: 'ok', model: { version: meta.model_version, threshold: 0.38, medium_floor: 0.23 } };
export const REQUESTS = {
  pending_age_seconds: null, watcher_timeout_seconds: 10, kinds: ['project', 'training', 'scoring'],
  scenarios: ['steady', 'data_drift', 'silent_decay', 'broken_file'], pace_choices: [0, 1, 2, 5], default_pace: 2, max_pace_seconds: 10,
};

export async function mockLive(page: Page, overrides: Record<string, Handler> = {}): Promise<{ calls: string[] }> {
  const calls: string[] = [];
  await page.route('**/api/**', async (route) => {
    const url = new URL(route.request().url());
    const path = url.pathname.replace(/^.*\/api\//, '/api/');
    calls.push(`${route.request().method()} ${path}`);
    for (const [prefix, handler] of Object.entries(overrides)) if (path === prefix || path.startsWith(`${prefix}?`)) return handler(route, url);
    if (path === '/api/health') return json(route, HEALTH);
    if (path === '/api/requests') return json(route, REQUESTS);
    if (path === '/api/runs') return json(route, data('runs.json'));
    const run = path.match(/^\/api\/runs\/([^/]+)(\/replay)?$/);
    if (run) return json(route, data(run[2] ? `replay/${run[1]}.json` : `runs/${run[1]}.json`));
    const plain = path.match(/^\/api\/(overview|training|eda|model|risk|trend|monitoring|cohorts)$/);
    if (plain) return json(route, data(`${plain[1]}.json`));
    if (path === '/api/db/schema') return json(route, data('db/schema.json'));
    return json(route, { detail: `not mocked: ${path}` }, 404);
  });
  return { calls };
}
export { meta };
