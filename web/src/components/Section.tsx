import type { ReactNode } from 'react';
import css from './Section.module.css';

/** A page section: mono eyebrow, h2, lead paragraph, content. `level` 1 renders the page's h1. */
export function Section({ eyebrow, title, lead, children, level = 2, testId, n, eyebrowTone = 'coral' }: {
  eyebrow?: ReactNode; title: ReactNode; lead?: ReactNode; children?: ReactNode; level?: 1 | 2; testId?: string; n?: number; eyebrowTone?: 'coral' | 'teal' | 'amber' | 'dim';
}) {
  const Heading = level === 1 ? 'h1' : 'h2';
  return (
    <section className={level === 1 ? css.page : css.section} data-testid={testId} data-n={n}>
      {eyebrow && <div className={`${css.eyebrow} ${css[eyebrowTone]}`}>{eyebrow}</div>}
      <Heading className={level === 1 ? css.h1 : css.h2} data-testid={level === 1 ? 'page-title' : undefined}>{title}</Heading>
      {lead && <p className={css.lead}>{lead}</p>}
      {children && <div className={css.body}>{children}</div>}
    </section>
  );
}
