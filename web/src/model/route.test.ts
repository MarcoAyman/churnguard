import { describe, expect, it } from 'vitest';
import { href, parseRoute } from './route';

describe('hash routes', () => {
  it('parses every screen', () => {
    expect(parseRoute('')).toEqual({ view: 'overview' });
    expect(parseRoute('#/')).toEqual({ view: 'overview' });
    expect(parseRoute('#/run')).toEqual({ view: 'run', runId: null, pin: null });
    expect(parseRoute('#/run/t1')).toEqual({ view: 'run', runId: 't1', pin: null });
    expect(parseRoute('#/run/t1/stage/s1/stage7-monitoring')).toEqual({ view: 'run', runId: 't1', pin: { runId: 's1', stage: 'stage7-monitoring' } });
    expect(parseRoute('#/training')).toEqual({ view: 'training' });
    expect(parseRoute('#/calls')).toEqual({ view: 'calls' });
    expect(parseRoute('#/monitoring')).toEqual({ view: 'monitoring' });
    expect(parseRoute('#/db')).toEqual({ view: 'db', object: null });
    expect(parseRoute('#/db/predictions')).toEqual({ view: 'db', object: 'predictions' });
    expect(parseRoute('#/nonsense')).toEqual({ view: 'overview' });
    expect(parseRoute('#main')).toEqual({ view: 'overview' });
  });
  it('round-trips through href', () => {
    for (const hash of ['#/', '#/run', '#/run/t1', '#/run/t1/stage/-/stage6-batch_scoring', '#/training', '#/calls', '#/monitoring', '#/db', '#/db/v_top_at_risk']) {
      expect(href(parseRoute(hash))).toBe(hash);
    }
  });
});
