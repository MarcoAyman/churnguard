/** Sentences every screen shares. Screen sentences live in copy/<screen>.ts; numbers always come in as arguments. */
import type { View } from '../model/route';

export const copy = {
  brand: 'ChurnGuard',
  nav: {
    overview: 'Overview', run: 'Pipeline run', training: 'Training story', calls: 'Who to call', monitoring: 'Monitoring', db: 'Database',
  } satisfies Record<View, string>,
  a11y: { skip: 'Skip to content', nav: 'Console pages', rail: 'The nine pipeline stages', lit: 'this page' },
  mode: {
    live: (host: string) => ({ word: 'LIVE', detail: host }),
    snapshot: (snapshotOf: string, codeVersion: string | null) => ({
      word: 'SNAPSHOT',
      detail: `of ${snapshotOf.slice(0, 10)}${codeVersion ? ` · ${codeVersion.slice(0, 7)}` : ''}`,
    }),
    model: (version: string) => `${version} production`,
    noModel: 'no production model',
    dbDown: 'The database is not reachable from the API. Start the stack: make up',
  },
  states: {
    loading: 'Loading',
    retry: 'Retry',
    failed: (detail: string) => `Could not load this page: ${detail}.`,
    noBackend: 'Neither the live API nor a snapshot answered. Build the snapshot with make export, or start the API.',
    missingFiles: 'Stage files missing or changed since the run (not shown):',
  },
  footer: 'Everything runs locally on 127.0.0.1. Classical ML, no LLM in the loop.',
};
