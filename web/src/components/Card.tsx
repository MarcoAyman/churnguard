import type { ReactNode } from 'react';
import css from './Card.module.css';

export function Card({ children, className = '', testId, tone }: { children: ReactNode; className?: string; testId?: string; tone?: 'coral' | 'amber' | 'teal' }) {
  return <div className={`${css.card} ${tone ? css[tone] : ''} ${className}`} data-testid={testId}>{children}</div>;
}

export function Stat({ label, value, note, tone }: { label: string; value: ReactNode; note?: ReactNode; tone?: 'coral' | 'amber' | 'teal' | 'ice' | 'lilac' }) {
  return (
    <div className={css.stat}>
      <span className={css.label}>{label}</span>
      <span className={`${css.value} ${tone ? css[`v-${tone}`] : ''}`}>{value}</span>
      {note && <span className={css.note}>{note}</span>}
    </div>
  );
}

export function Grid({ children, min = 260 }: { children: ReactNode; min?: number }) {
  return <div className={css.grid} style={{ ['--min' as string]: `${min}px` }}>{children}</div>;
}
