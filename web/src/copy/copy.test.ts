import { describe, expect, it } from 'vitest';
import { copy } from './index';

describe('shared copy', () => {
  it('names the six screens in design order', () => {
    expect(Object.values(copy.nav)).toEqual(['Overview', 'Pipeline run', 'Training story', 'Who to call', 'Monitoring', 'Database']);
  });
  it('describes both modes from data', () => {
    expect(copy.mode.live('127.0.0.1:8000')).toEqual({ word: 'LIVE', detail: '127.0.0.1:8000' });
    expect(copy.mode.snapshot('2026-12-18T16:21:30+00:00', 'fe87215550db40e382863b198afe33b96dbb595a')).toEqual({ word: 'SNAPSHOT', detail: 'of 2026-12-18 · fe87215' });
    expect(copy.mode.snapshot('2026-12-18T16:21:30+00:00', null).detail).toBe('of 2026-12-18');
    expect(copy.mode.model('v3.0.1')).toBe('v3.0.1 production');
  });
  it('says what failed', () => {
    expect(copy.states.failed('database: DatabaseUnavailable')).toBe('Could not load this page: database: DatabaseUnavailable.');
  });
});
