import { describe, expect, it } from 'vitest';
import { LIT, STAGES, family } from './stages';
import { toneOf } from './status';

describe('stages', () => {
  it('lists the nine stages in the core.stages order', () => {
    expect(STAGES.map((s) => s.dir)).toEqual([
      'stage0-ingest', 'stage1-data_cleaning', 'stage2-eda', 'stage3-feature_engineering', 'stage4-training',
      'stage5-evaluation_registry', 'stage6-batch_scoring', 'stage7-monitoring', 'stage8-reporting',
    ]);
  });
  it('colours stages 0 to 5 teal, 6 amber, 7 and 8 coral', () => {
    expect(STAGES.map((s) => family(s.n))).toEqual(['teal', 'teal', 'teal', 'teal', 'teal', 'teal', 'amber', 'coral', 'coral']);
  });
  it('lights the stages each page is about', () => {
    expect(LIT.training).toEqual([0, 1, 2, 3, 4, 5]);
    expect(LIT.calls).toEqual([6, 8]);
    expect(LIT.monitoring).toEqual([7]);
    expect(LIT.overview).toHaveLength(9);
  });
  it('gives every status word a tone', () => {
    expect(toneOf('OK')).toBe('teal');
    expect(toneOf('warn')).toBe('amber');
    expect(toneOf('CRITICAL')).toBe('coral');
    expect(toneOf('RUNNING')).toBe('ice');
    expect(toneOf('ONBOARDING')).toBe('lilac');
    expect(toneOf('NOT IN RUN')).toBe('dim');
    expect(toneOf('something else')).toBe('dim');
  });
});
