export type View = 'overview' | 'run' | 'training' | 'calls' | 'monitoring' | 'db';
export interface Pin { runId: string; stage: string }
export type Route =
  | { view: 'overview' }
  | { view: 'run'; runId: string | null; pin: Pin | null }
  | { view: 'training' }
  | { view: 'calls' }
  | { view: 'monitoring' }
  | { view: 'db'; object: string | null };

export const VIEWS: View[] = ['overview', 'run', 'training', 'calls', 'monitoring', 'db'];

export function parseRoute(hash: string): Route {
  if (!hash.startsWith('#/') && hash !== '') return { view: 'overview' };
  const parts = hash.replace(/^#\/?/, '').split('/').filter(Boolean).map(decodeURIComponent);
  switch (parts[0]) {
    case 'run':
      return {
        view: 'run',
        runId: parts[1] ?? null,
        pin: parts[2] === 'stage' && parts[3] && parts[4] ? { runId: parts[3], stage: parts[4] } : null,
      };
    case 'training':
    case 'calls':
    case 'monitoring':
      return { view: parts[0] };
    case 'db':
      return { view: 'db', object: parts[1] ?? null };
    default:
      return { view: 'overview' };
  }
}

const enc = encodeURIComponent;
export function href(route: Route): string {
  switch (route.view) {
    case 'overview':
      return '#/';
    case 'run':
      if (!route.runId) return '#/run';
      return route.pin ? `#/run/${enc(route.runId)}/stage/${enc(route.pin.runId)}/${enc(route.pin.stage)}` : `#/run/${enc(route.runId)}`;
    case 'db':
      return route.object ? `#/db/${enc(route.object)}` : '#/db';
    default:
      return `#/${route.view}`;
  }
}
