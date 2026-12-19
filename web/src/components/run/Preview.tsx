/** The sha256-verified preview of a stage's primary output: a table (first rows), JSON, markdown, or a note when the
 * file is binary, changed since the run, missing, or raw dataset rows withheld from the snapshot. */
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import type { Preview as PreviewBody } from '../../api/types';
import { runCopy } from '../../copy/run';
import { MISSING } from '../../model/format';
import { DataTable } from '../DataTable';
import css from './Drawer.module.css';

export function Preview({ preview }: { preview: PreviewBody }) {
  const d = runCopy.drawer;
  const columns = preview.columns ?? [];
  return (
    <div className={css.preview} data-testid="drawer-preview" data-kind={preview.kind}>
      <div className={css.previewHead}>
        <h3 className={css.colTitle}>{d.preview}</h3>
        <span className={css.path}>{preview.path}</span>
        {preview.kind === 'table' && preview.rows && (
          <span className={css.note2}>{d.rows(preview.rows.length, preview.total_rows ?? preview.rows.length)}</span>
        )}
      </div>
      {preview.kind === 'table' && preview.rows && (
        <div className={css.tableWrap}>
          <DataTable caption={preview.path} minWidth={Math.max(480, columns.length * 120)}
            columns={columns.map((c) => ({ key: c, label: c, mono: true }))}
            rows={preview.rows.map((r) => Object.fromEntries(columns.map((c, i) => [c, r[i] === null ? MISSING : String(r[i])])))} />
        </div>
      )}
      {preview.kind === 'json' && <pre className={css.code}>{JSON.stringify(preview.json, null, 1)}</pre>}
      {preview.kind === 'markdown' && <div className={css.markdown}><ReactMarkdown remarkPlugins={[remarkGfm]}>{preview.text ?? ''}</ReactMarkdown></div>}
      {preview.kind === 'binary' && <p className={css.note2}>{d.binary(preview.bytes ?? 0)}</p>}
      {preview.kind === 'changed' && <p className={css.warn}>{d.changed}</p>}
      {preview.kind === 'missing' && <p className={css.warn}>{d.missing}</p>}
      {preview.kind === 'withheld' && (
        <p className={css.note2}>{d.withheld(preview.total_rows ?? 0)} <span className="mono">{columns.join(', ')}</span></p>
      )}
    </div>
  );
}
