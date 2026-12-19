import type { ReactNode } from 'react';
import css from './DataTable.module.css';

export interface ColumnDef { key: string; label: string; align?: 'left' | 'right'; mono?: boolean; width?: string }

/** A plain table in its own scroll box (wide tables never scroll the page). Missing cells print an em dash.
 * `maxHeight` makes long tables scroll inside the box too, with the head row kept in view. */
export function DataTable({ columns, rows, caption, minWidth = 720, testId, rowKey, maxHeight }: {
  columns: ColumnDef[]; rows: Record<string, ReactNode>[]; caption: string; minWidth?: number; testId?: string; rowKey?: (row: Record<string, ReactNode>, i: number) => string;
  maxHeight?: number;
}) {
  return (
    <div className={css.box} data-testid={testId} tabIndex={0} role="region" aria-label={caption} style={maxHeight ? { maxHeight, overflowY: 'auto' } : undefined}>
      <table className={css.table} style={{ minWidth }}>
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr>{columns.map((c) => <th key={c.key} scope="col" style={{ width: c.width, textAlign: c.align ?? 'left' }}>{c.label}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={rowKey ? rowKey(row, i) : i}>
              {columns.map((c, j) => {
                const Cell = j === 0 ? 'th' : 'td';
                return (
                  <Cell key={c.key} scope={j === 0 ? 'row' : undefined} className={c.mono ? 'mono' : undefined} style={{ textAlign: c.align ?? 'left' }}>
                    {row[c.key] ?? '\u2014'}
                  </Cell>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
