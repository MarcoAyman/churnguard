import { describe, expect, it } from 'vitest';
import { copy } from './index';
import { databaseCopy } from './database';
import { trainingCopy } from './training';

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

describe('training golden-check copy', () => {
  const g = { status: 'match', compared: 33, passed: 33, failed: 0, runId: 'ccac1cca', byProject: true };
  it('names the run that reproduced the production version and why the production run has no check', () => {
    expect(trainingCopy.goldenReproduced(g, 'v3.0.2')).toBe(
      'Golden check: Run project ccac1cca re-trained v3.0.2 and matched all 33 pinned golden values exactly; the production run came before the golden file was pinned.');
    expect(trainingCopy.goldenReproduced({ ...g, status: 'mismatch', passed: 31, failed: 2, byProject: false }, 'v3.0.2')).toBe(
      'Golden check: Training run ccac1cca re-trained v3.0.2: 31 of 33 pinned golden values matched, 2 did not (mismatch); the production run came before the golden file was pinned.');
  });
  it('the source line states the reproduction instead of hedging, and keeps the old line without one', () => {
    expect(trainingCopy.source('v3.0.2', '3887f1b9', 'ccac1cca', 33)).toContain('re-trained the same version and matched all 33 pinned golden values');
    expect(trainingCopy.source('v3.0.2', '3887f1b9', 'ccac1cca')).toContain('trained the same version again');
    expect(trainingCopy.source('v3.0.2', '3887f1b9', '3887f1b9', 33)).toBe('This is run 3887f1b9, the training run behind the production model v3.0.2.');
  });
});

describe('database writer copy', () => {
  it('names the runner beside the stage writers', () => {
    expect(databaseCopy.writtenBy([6, 7, 8], 'opens_every_run')).toBe('opened by every run, updated by stages 6, 7 and 8');
    expect(databaseCopy.writtenBy([5], 'logs_every_stage')).toBe('written by every stage (run log)');
    expect(databaseCopy.writtenBy([6])).toBe('written by stage 6');
    expect(databaseCopy.writtenBy([])).toBe('written by no stage');
    expect(databaseCopy.enumType('risk_tier')).toBe('risk_tier (enum)');
  });
});
