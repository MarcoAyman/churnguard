import type { View } from './route';

export type Family = 'teal' | 'amber' | 'coral';
export interface StageMeta { n: number; dir: string; short: string }

/** core/stages.py names; short labels as on the banner. */
export const STAGES: StageMeta[] = [
  { n: 0, dir: 'stage0-ingest', short: 'ingest' },
  { n: 1, dir: 'stage1-data_cleaning', short: 'clean' },
  { n: 2, dir: 'stage2-eda', short: 'EDA' },
  { n: 3, dir: 'stage3-feature_engineering', short: 'features' },
  { n: 4, dir: 'stage4-training', short: 'train' },
  { n: 5, dir: 'stage5-evaluation_registry', short: 'registry' },
  { n: 6, dir: 'stage6-batch_scoring', short: 'score' },
  { n: 7, dir: 'stage7-monitoring', short: 'monitor' },
  { n: 8, dir: 'stage8-reporting', short: 'report' },
];
export const family = (n: number): Family => (n <= 5 ? 'teal' : n === 6 ? 'amber' : 'coral');
const ALL = STAGES.map((s) => s.n);
export const LIT: Record<View, number[]> = {
  overview: ALL, run: ALL, training: [0, 1, 2, 3, 4, 5], calls: [6, 8], monitoring: [7], db: ALL,
};
