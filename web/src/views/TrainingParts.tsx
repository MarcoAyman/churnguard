/** Pieces the Training story sections share: the numbered section and the table effect bar. */
import type { ReactNode } from 'react';
import { Section } from '../components/Section';
import css from './Training.module.css';

/** A numbered section: the stage number in its family colour, the eyebrow, h2 and lead. */
export function Numbered({ n, eyebrow, title, lead, children }: { n: number; eyebrow: string; title: ReactNode; lead: ReactNode; children: ReactNode }) {
  return (
    <Section testId="training-section" n={n} eyebrowTone="teal" title={title} lead={lead}
      eyebrow={<span className={css.kicker}><span className={css.n}>{n}</span>{eyebrow}</span>}>
      <div className={css.stack}>{children}</div>
    </Section>
  );
}

export const BAND_TONE: Record<string, string> = { large: 'coral', strong: 'coral', medium: 'amber', moderate: 'amber', small: 'ice', weak: 'dim', negligible: 'dim' };
export const SIGNAL_TONE: Record<string, string> = { strong: 'coral', moderate: 'amber', weak: 'text', negligible: 'dim' };

/** A table cell bar: |value| against the scale, grown once; an optional dashed rule line. */
export function EffectBar({ value, scale, band, text, rule }: { value: number; scale: number; band: string; text: string; rule?: { at: number; label: string } }) {
  return (
    <span className={css.effect}>
      <span className={css.track} aria-hidden="true">
        <span className={`${css.fill} ${css[`f-${BAND_TONE[band] ?? 'dim'}`]}`} style={{ width: `${Math.max(1.5, Math.min(100, (Math.abs(value) / scale) * 100))}%` }} />
        {rule && <span className={css.rule} style={{ left: `${(rule.at / scale) * 100}%` }} title={rule.label} />}
      </span>
      <span className={css.effectValue}>{text}</span>
    </span>
  );
}

