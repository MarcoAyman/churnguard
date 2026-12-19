/** Database.dc.html: ten table cards in their fixed colours (PK chip, FK chips in the target's colour), the selected
 * object's columns and relations, six dashed view cards, its rows (live) and, on predictions, the lineage lookup.
 * Bodies: /api/db/schema, /api/db/{object} and /api/lineage/{id} (live), data/db/schema.json and data/lineage/ (snapshot). */
import { useEffect, useRef, useState, type CSSProperties, type FormEvent } from 'react';
import type { DbSchemaBody, DbTable, LineageRow } from '../api/types';
import { useClient } from '../app/ConsoleContext';
import { useReducedMotion } from '../app/useReducedMotion';
import { useResource } from '../app/useResource';
import { DataTable } from '../components/DataTable';
import { Section } from '../components/Section';
import { ErrorState, Loaded, Loading } from '../components/States';
import { copy } from '../copy';
import { databaseCopy as c } from '../copy/database';
import {
  DEFAULT_LIMIT, ROW_LIMITS, cellText, colourVar, columnRows, findObject, fkChips, hasColour, lineageGroups, objectColumns, objectName,
  objectRows, orderedTables, parseId, readByViews, referencedBy, stageNumbers, type DbObject,
} from '../model/database';
import { href } from '../model/route';
import css from './Database.module.css';

type Hover = { hover: string | null; setHover: (name: string | null) => void };
const tint = (name: string) => ({ ['--c' as string]: colourVar(name) }) as CSSProperties;
const link = (name: string) => href({ view: 'db', object: name });

export function Database({ object }: { object: string | null }) {
  const client = useClient();
  const res = useResource(() => client.dbSchema(), [client]);
  const live = client.mode.kind === 'live';
  return (
    <>
      <header className={css.head}>
        <div className={css.headText}>
          <div className={css.eyebrow}>{c.eyebrow(live)}</div>
          <h1 className={css.h1} data-testid="page-title">
            {res.status === 'ready' ? c.title(res.data.tables.length, res.data.views.length) : copy.nav.db}
          </h1>
          <p className={css.lead}>{c.lead}</p>
        </div>
        <div className={css.legend}>
          <span><span className={`${css.keyMark} ${css.pkMark}`}>{c.pk}</span>{c.legendPk}</span>
          <span style={tint('batch_runs')}><span className={`${css.keyMark} ${css.fkMark}`}>{c.fk}</span>{c.legendFk}</span>
        </div>
      </header>
      <Loaded res={res}>{(schema) => <Body schema={schema} object={object} live={live} />}</Loaded>
    </>
  );
}

function Body({ schema, object, live }: { schema: DbSchemaBody; object: string | null; live: boolean }) {
  const [hover, setHover] = useState<string | null>(null);
  const selected = findObject(schema, object);
  const detail = useRef<HTMLElement>(null);
  const picked = useRef(false);
  const reduced = useReducedMotion();
  const name = selected ? objectName(selected) : null;
  useEffect(() => {
    if (!picked.current || !detail.current) return;
    picked.current = false;
    const top = detail.current.getBoundingClientRect().top;
    if (top < 0 || top > window.innerHeight * 0.6) detail.current.scrollIntoView({ behavior: reduced ? 'auto' : 'smooth', block: 'start' });
    detail.current.focus({ preventScroll: true });
  }, [name, reduced]);
  const pick = () => { picked.current = true; };
  const h: Hover = { hover, setHover };
  return (
    <div className={css.page}>
      <nav className={css.cards} aria-label={c.tablesLabel}>
        {orderedTables(schema).map((t) => <TableCard key={t.name} t={t} selected={name === t.name} h={h} onPick={pick} />)}
      </nav>
      <section ref={detail} tabIndex={-1} className={css.detailWrap} aria-label={name ? c.columnsLabel(name) : undefined}>
        {selected ? <Detail o={selected} schema={schema} h={h} onPick={pick} /> : <p className={css.unknown}>{c.unknown(object ?? '')}</p>}
        {selected && <RowsPanel o={selected} live={live} />}
        {selected && objectName(selected) === 'predictions' && <Lineage live={live} />}
      </section>
      <Section title={c.viewsTitle(schema.views.length)} lead={c.viewsLead}>
        <div className={css.viewGrid}>
          {schema.views.map((v) => (
            <a key={v.name} href={link(v.name)} onClick={pick} className={css.viewCard} data-testid="db-view-card" data-view={v.name}
              aria-current={name === v.name ? 'true' : undefined} aria-label={c.open(v.name)}>
              <span className={css.viewHead}>
                <span className={css.viewName}>{v.name}</span>
                <span className={css.count}>{c.rows(v.rows)}</span>
              </span>
              <span className={css.purpose}>{c.purpose[v.name] ?? ''}</span>
              <span className={css.reads}>
                <span className={css.readsWord}>{c.reads.toLowerCase()}</span>
                {v.reads.map((r) => <span key={r} className={hasColour(r) ? css.refChip : css.viewChip} style={tint(r)}>{r}</span>)}
              </span>
            </a>
          ))}
        </div>
      </Section>
    </div>
  );
}

function FkChip({ column, table, target, h }: { column: string; table: string; target: string; h: Hover }) {
  return (
    <span className={css.fkChip} style={tint(table)} title={c.fkTitle(column, table, target)}
      onMouseEnter={() => h.setHover(table)} onMouseLeave={() => h.setHover(null)}>
      {c.fkChip(column, table)}
    </span>
  );
}

function TableCard({ t, selected, h, onPick }: { t: DbTable; selected: boolean; h: Hover; onPick: () => void }) {
  return (
    <a href={link(t.name)} onClick={onPick} className={css.card} style={tint(t.name)} data-testid="db-table-card" data-table={t.name}
      aria-current={selected ? 'true' : undefined} data-highlight={h.hover === t.name ? 'true' : undefined}>
      <span className={css.cardHead}>
        <span className={css.swatch} aria-hidden="true" />
        <span className={css.cardName}>{t.name}</span>
        <span className={css.count}>{c.cols(t.columns.length)}</span>
      </span>
      <span className={css.purpose}>{c.purpose[t.name] ?? ''}</span>
      <span className={css.cardMeta}>
        <span className={css.rowsCount}>{c.rows(t.rows)}</span>
        <span>{c.writtenBy(stageNumbers(t.writers), t.runner_writes)}</span>
        {t.insert_only && <span className={css.insertOnly} title={c.insertOnlyTitle}>{c.insertOnly}</span>}
      </span>
      <span className={css.chips}>
        <span className={css.pkChip}><strong>{c.pk}</strong> {t.primary_key.join(', ')}</span>
        {fkChips(t).map((f) => <FkChip key={f.column} column={f.column} table={f.table} target={f.ref_column} h={h} />)}
      </span>
    </a>
  );
}

function Detail({ o, schema, h, onPick }: { o: DbObject; schema: DbSchemaBody; h: Hover; onPick: () => void }) {
  const name = objectName(o);
  const cols = columnRows(o);
  const refBy = o.kind === 'table' ? referencedBy(schema, name) : [];
  const views = readByViews(schema, name);
  return (
    <div className={`${css.detail} ${o.kind === 'view' ? css.detailView : ''}`} style={tint(name)} data-testid="db-columns" data-object={name}>
      <div className={css.detailHead}>
        {o.kind === 'table' && <span className={css.bigSwatch} aria-hidden="true" />}
        <h2 className={css.detailName}>{name}</h2>
        {o.kind === 'table' && o.table.insert_only && <span className={css.insertOnly} title={c.insertOnlyTitle}>{c.insertOnly}</span>}
        <span className={css.detailMeta}>
          {o.kind === 'table'
            ? c.detailMeta(c.writtenBy(stageNumbers(o.table.writers), o.table.runner_writes), cols.length, fkChips(o.table).length, o.table.rows)
            : c.viewMeta(cols.length, o.view.rows)}
        </span>
      </div>
      <p className={css.purposeLead}>{c.purpose[name] ?? ''}</p>
      <div className={css.relations}>
        {o.kind === 'table' ? (
          <span className={css.relation}>
            {c.referencedBy}
            {refBy.length ? refBy.map((r) => <a key={r} href={link(r)} onClick={onPick} className={css.refChip} style={tint(r)}>{r}</a>) : <span className={css.dimWord}>{c.noTable}</span>}
          </span>
        ) : (
          <span className={css.relation}>
            {c.reads}
            {o.view.reads.map((r) => <a key={r} href={link(r)} onClick={onPick} className={hasColour(r) ? css.refChip : css.viewChip} style={tint(r)}>{r}</a>)}
          </span>
        )}
        <span className={css.relation}>
          {c.readBy}
          {views.length ? views.map((v) => <a key={v} href={link(v)} onClick={onPick} className={css.viewChip}>{v}</a>) : <span className={css.dimWord}>{c.none}</span>}
        </span>
      </div>
      <ul className={css.columns}>
        {cols.map((col) => (
          <li key={col.name} className={css.column}>
            <span className={css.key} style={col.ref ? tint(col.ref.table) : undefined} data-key={col.key || undefined}>{col.key}</span>
            <span className={css.colName} data-key={col.key || undefined}>{col.name}</span>
            <span className={css.colType} title={col.enum ? c.enumTitle(col.type, col.enum) : undefined}>{col.enum ? c.enumType(col.type) : col.type}</span>
            {col.ref ? (
              <span className={css.colRef} style={tint(col.ref.table)} onMouseEnter={() => h.setHover(col.ref!.table)} onMouseLeave={() => h.setHover(null)}>
                {c.columnRef(col.ref.table, col.ref.column)}
              </span>
            ) : <span />}
          </li>
        ))}
      </ul>
    </div>
  );
}

function RowsPanel({ o, live }: { o: DbObject; live: boolean }) {
  const name = objectName(o);
  return (
    <div className={css.panel} data-testid="db-rows" data-object={name}>
      <h3 className={css.panelTitle}>{c.rowsTitle(name)}</h3>
      {live ? <LiveRows o={o} /> : (
        <div className={css.snapshotRows}>
          <p className={css.snapshotCount}>{c.snapshotCount(objectRows(o), name)}</p>
          <p className={css.snapshotNote} data-testid="snapshot-note">{c.snapshotNote}</p>
        </div>
      )}
    </div>
  );
}

function LiveRows({ o }: { o: DbObject }) {
  const client = useClient();
  const name = objectName(o);
  const runFilter = o.kind === 'table' && o.table.has_run_filter;
  const [limit, setLimit] = useState<number>(DEFAULT_LIMIT);
  const [run, setRun] = useState<string | null>(null);
  useEffect(() => setRun(null), [name]);
  const rows = useResource(() => client.dbRows(name, limit, runFilter ? run : null), [client, name, limit, run, runFilter]);
  const runs = useResource(() => (runFilter ? client.runs() : Promise.resolve(null)), [client, runFilter]);
  const cols = objectColumns(o).length;
  return (
    <>
      <div className={css.controls}>
        <label className={css.control}>
          <span>{c.limit}</span>
          <select value={limit} onChange={(e) => setLimit(Number(e.target.value))}>
            {ROW_LIMITS.map((n) => <option key={n} value={n}>{n.toLocaleString('en-US')}</option>)}
          </select>
        </label>
        {runFilter ? (
          <label className={css.control}>
            <span>{c.run}</span>
            <select value={run ?? ''} onChange={(e) => setRun(e.target.value || null)}>
              <option value="">{c.allRuns}</option>
              {runs.status === 'ready' && runs.data?.runs.map((r) => <option key={r.batch_run_id} value={r.batch_run_id}>{r.run_id}</option>)}
            </select>
          </label>
        ) : <span className={css.dimWord}>{c.noRunColumn}</span>}
        {rows.status === 'ready' && rows.data && <span className={css.showing}>{c.showing(rows.data.rows.length, rows.data.total)}</span>}
      </div>
      {rows.status === 'loading' && <Loading />}
      {rows.status === 'error' && <ErrorState error={rows.error} retry={rows.retry} />}
      {rows.status === 'ready' && rows.data && (rows.data.rows.length === 0 ? <p className={css.dimWord}>{c.noRows}</p> : (
        <DataTable caption={c.rowsCaption(name)} minWidth={Math.max(720, cols * 150)} maxHeight={480}
          columns={rows.data.columns.map((col, i) => ({ key: `c${i}`, label: col, mono: true }))}
          rows={rows.data.rows.map((r) => Object.fromEntries(r.map((v, i) => {
            const text = cellText(v);
            return [`c${i}`, <span className={css.cell} title={text}>{text}</span>];
          })))} />
      ))}
    </>
  );
}

function Lineage({ live }: { live: boolean }) {
  const client = useClient();
  const exported = client.mode.kind === 'snapshot' ? client.mode.meta.lineage_ids : [];
  const [text, setText] = useState('');
  const [state, setState] = useState<
    { kind: 'idle' } | { kind: 'invalid' } | { kind: 'loading'; id: number } | { kind: 'found'; id: number; row: LineageRow } | { kind: 'missing'; id: number } | { kind: 'error'; id: number; error: Error }
  >({ kind: 'idle' });
  const lookUp = (id: number) => {
    setState({ kind: 'loading', id });
    client.lineage(id).then(
      (row) => setState(row ? { kind: 'found', id, row } : { kind: 'missing', id }),
      (error: unknown) => setState({ kind: 'error', id, error: error instanceof Error ? error : new Error(String(error)) }),
    );
  };
  const submit = (e: FormEvent) => {
    e.preventDefault();
    const id = parseId(text);
    if (id === null) setState({ kind: 'invalid' });
    else lookUp(id);
  };
  const pickId = (id: number) => { setText(String(id)); lookUp(id); };
  return (
    <div className={css.panel} data-testid="lineage">
      <h3 className={css.panelTitle}>{c.lineageTitle}</h3>
      <p className={css.panelLead}>{c.lineageLead}</p>
      <form className={css.lookup} onSubmit={submit}>
        <label className={css.control}>
          <span>{c.lineageLabel}</span>
          <input data-testid="lineage-input" inputMode="numeric" autoComplete="off" value={text} placeholder={exported[0] ? String(exported[0]) : ''}
            onChange={(e) => setText(e.target.value)} aria-describedby="lineage-message" />
        </label>
        <button type="submit" className={css.button} disabled={state.kind === 'loading'}>{state.kind === 'loading' ? c.looking : c.lookup}</button>
      </form>
      {!live && exported.length > 0 && (
        <div className={css.exported}>
          <span className={css.dimWord}>{c.exported}</span>
          {exported.map((id) => <button key={id} type="button" className={css.idButton} onClick={() => pickId(id)}>{id}</button>)}
        </div>
      )}
      <div id="lineage-message" aria-live="polite">
        {state.kind === 'invalid' && <p className={css.message}>{c.invalid}</p>}
        {state.kind === 'missing' && <p className={css.message} data-testid="lineage-result" data-found="false">{live ? c.notFound(state.id) : c.notExported(state.id, exported.length)}</p>}
        {state.kind === 'error' && <ErrorState error={state.error} retry={() => lookUp(state.id)} />}
        {state.kind === 'found' && <LineageResult id={state.id} row={state.row} />}
      </div>
    </div>
  );
}

function LineageResult({ id, row }: { id: number; row: LineageRow }) {
  return (
    <div className={css.lineage} data-testid="lineage-result" data-found="true">
      <h4 className={css.lineageTitle}>{c.resultTitle(id)}</h4>
      <div className={css.lineageGroups}>
        {lineageGroups(row).map((g) => (
          <div key={g.table ?? 'other'} className={css.group} style={g.table ? tint(g.table) : undefined}>
            <span className={css.groupTitle}>{c.groups[g.table ?? 'other']}{g.table && <span className={css.groupTable}>{g.table}</span>}</span>
            <dl className={css.groupList}>
              {g.items.map((i) => <div key={i.key}><dt>{i.key}</dt><dd>{cellText(i.value)}</dd></div>)}
            </dl>
          </div>
        ))}
      </div>
    </div>
  );
}
