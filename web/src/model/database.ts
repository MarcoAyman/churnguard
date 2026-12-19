/** Database.dc.html derivations over /api/db/schema: card order, relations, column keys and the lineage groups. */
import type { Column, DbSchemaBody, DbTable, DbView, LineageRow, Scalar } from '../api/types';
import { TABLE_COLOURS } from '../styles/tokens';

export type TableName = keyof typeof TABLE_COLOURS;
/** The table the console selects when the route names none. */
export const DEFAULT_OBJECT = 'predictions';
/** Rows the live rows panel asks for (spec decision 4: 1,000 by default, 10,000 at most). */
export const ROW_LIMITS = [100, 1000, 10000] as const;
export const DEFAULT_LIMIT = 1000;

const ORDER = Object.keys(TABLE_COLOURS);
export const hasColour = (name: string): name is TableName => ORDER.includes(name);
/** The CSS variable that holds a table's fixed colour; views and unknown names take plain text colour. */
export const colourVar = (name: string): string => (hasColour(name) ? `var(--t-${name})` : 'var(--text)');

/** Tables in pipeline order (the order of the fixed colours: training rows first, monitor results last). */
export function orderedTables(schema: DbSchemaBody): DbTable[] {
  const rank = (t: DbTable) => (hasColour(t.name) ? ORDER.indexOf(t.name) : ORDER.length);
  return [...schema.tables].sort((a, b) => rank(a) - rank(b) || a.name.localeCompare(b.name));
}

/** "stage6-batch_scoring" gives 6. */
export const stageNumbers = (writers: string[]): number[] =>
  [...new Set(writers.map((w) => /^stage(\d+)/.exec(w)?.[1]).filter((n): n is string => n !== undefined).map(Number))].sort((a, b) => a - b);

/** One chip per foreign-key column. */
export const fkChips = (t: DbTable) => t.foreign_keys.filter((f, i, all) => all.findIndex((g) => g.column === f.column) === i);

export const fkTargets = (t: DbTable): string[] => [...new Set(t.foreign_keys.map((f) => f.table))];

/** The tables whose foreign keys point at this one, in pipeline order. */
export function referencedBy(schema: DbSchemaBody, name: string): string[] {
  return orderedTables(schema).filter((t) => t.name !== name && t.foreign_keys.some((f) => f.table === name)).map((t) => t.name);
}

/** The views that read this object. */
export const readByViews = (schema: DbSchemaBody, name: string): string[] => schema.views.filter((v) => v.reads.includes(name)).map((v) => v.name);

export type DbObject = { kind: 'table'; table: DbTable } | { kind: 'view'; view: DbView };

export function findObject(schema: DbSchemaBody, name: string | null): DbObject | null {
  const wanted = name ?? DEFAULT_OBJECT;
  const table = schema.tables.find((t) => t.name === wanted);
  if (table) return { kind: 'table', table };
  const view = schema.views.find((v) => v.name === wanted);
  return view ? { kind: 'view', view } : null;
}

export const objectName = (o: DbObject): string => (o.kind === 'table' ? o.table.name : o.view.name);
export const objectColumns = (o: DbObject): Column[] => (o.kind === 'table' ? o.table.columns : o.view.columns);
export const objectRows = (o: DbObject): number => (o.kind === 'table' ? o.table.rows : o.view.rows);

export interface ColumnRow {
  key: 'PK' | 'FK' | ''; name: string; type: string; enum: string[] | null; nullable: boolean; ref: { table: string; column: string } | null;
}

/** Columns with their key and, for a foreign key, the table and column it points to. */
export function columnRows(o: DbObject): ColumnRow[] {
  const fks = o.kind === 'table' ? o.table.foreign_keys : [];
  return objectColumns(o).map((c) => {
    const fk = c.fk ?? (() => {
      const f = fks.find((x) => x.column === c.name);
      return f ? { table: f.table, column: f.ref_column } : null;
    })();
    return { key: c.pk ? 'PK' : fk ? 'FK' : '', name: c.name, type: c.type, enum: c.enum ?? null, nullable: c.nullable, ref: fk };
  });
}

/** A database cell as text: null prints as an em dash, JSON values as JSON. */
export function cellText(v: unknown): string {
  if (v === null || v === undefined) return '\u2014';
  if (typeof v === 'object') return JSON.stringify(v);
  return String(v);
}

/** A prediction id typed by hand: a positive whole number, else null. */
export function parseId(text: string): number | null {
  const t = text.trim();
  if (!/^\d+$/.test(t)) return null;
  const n = Number(t);
  return Number.isSafeInteger(n) && n > 0 ? n : null;
}

/** The lineage row in four groups, each in the colour of the table it comes from; keys no group names go last. */
export const LINEAGE_GROUPS: { table: TableName; keys: string[] }[] = [
  { table: 'predictions', keys: ['prediction_id', 'customer_id', 'as_of_date', 'churn_probability', 'risk_tier'] },
  { table: 'batch_runs', keys: ['batch_run_id', 'run_dir', 'source_file', 'source_sha256', 'config_sha256', 'code_version'] },
  {
    table: 'model_versions',
    keys: ['model_version', 'model_sha256', 'bundle_sha256', 'reference_profile_sha256', 'feature_set_sha256', 'mlflow_run_id', 'git_sha', 'data_source_sha256', 'trained_by_run_id'],
  },
  { table: 'customer_outcomes', keys: ['outcome_churned', 'outcome_churn_date', 'window_start', 'window_end'] },
];

export function lineageGroups(row: LineageRow): { table: TableName | null; items: { key: string; value: Scalar }[] }[] {
  const named = new Set(LINEAGE_GROUPS.flatMap((g) => g.keys));
  const groups: { table: TableName | null; items: { key: string; value: Scalar }[] }[] = LINEAGE_GROUPS.map((g) => ({
    table: g.table, items: g.keys.filter((k) => k in row).map((k) => ({ key: k, value: row[k] })),
  }));
  const rest = Object.keys(row).filter((k) => !named.has(k)).map((k) => ({ key: k, value: row[k] }));
  if (rest.length) groups.push({ table: null, items: rest });
  return groups.filter((g) => g.items.length);
}
