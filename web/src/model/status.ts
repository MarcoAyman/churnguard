export type Tone = 'teal' | 'amber' | 'coral' | 'ice' | 'lilac' | 'dim';
const TONES: Record<string, Tone> = {
  OK: 'teal', PASS: 'teal', NONE: 'teal', COMPLETED: 'teal', MATCH: 'teal', PRODUCTION: 'teal', LIVE: 'teal',
  WARN: 'amber', WARNING: 'amber', MEDIUM: 'amber', MISSED: 'amber', STAGING: 'amber', SNAPSHOT: 'amber',
  CRITICAL: 'coral', FAILED: 'coral', ERROR: 'coral', HIGH: 'coral', REJECTED: 'coral', MISMATCH: 'coral',
  RUNNING: 'ice', LOW: 'ice', ONBOARDING: 'lilac',
};
export const toneOf = (word: string): Tone => TONES[word.toUpperCase()] ?? 'dim';
