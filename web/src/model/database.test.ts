import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import type { DbSchemaBody, LineageRow, MetaBody } from '../api/types';
import { TABLE_COLOURS } from '../styles/tokens';
import {
  DEFAULT_OBJECT, cellText, colourVar, columnRows, findObject, fkChips, fkTargets, hasColour, lineageGroups, objectName, objectRows,
  orderedTables, parseId, readByViews, referencedBy, stageNumbers,
} from './database';

const read = <T>(rel: string): T => JSON.parse(readFileSync(new URL(`../../public/data/${rel}`, import.meta.url), 'utf-8')) as T;
const schema = read<DbSchemaBody>('db/schema.json');
const meta = read<MetaBody>('meta.json');

describe('database mappers on the committed snapshot', () => {
  it('orders the ten tables by their fixed colours and gives each one', () => {
    const tables = orderedTables(schema);
    expect(tables.map((t) => t.name)).toEqual(Object.keys(TABLE_COLOURS));
    tables.forEach((t) => expect(colourVar(t.name)).toBe(`var(--t-${t.name})`));
    expect(hasColour('v_top_at_risk')).toBe(false);
    expect(colourVar('v_top_at_risk')).toBe('var(--text)');
  });
  it('reads writers as stage numbers', () => {
    expect(stageNumbers(['stage7-monitoring', 'stage6-batch_scoring', 'stage6-batch_scoring'])).toEqual([6, 7]);
    expect(stageNumbers([])).toEqual([]);
    schema.tables.forEach((t) => expect(stageNumbers(t.writers)).toHaveLength(new Set(t.writers).size));
  });
  it('has one chip per foreign-key column, each pointing at a known table', () => {
    const names = new Set(schema.tables.map((t) => t.name));
    for (const t of schema.tables) {
      const chips = fkChips(t);
      expect(new Set(chips.map((c) => c.column)).size).toBe(chips.length);
      chips.forEach((c) => expect(names.has(c.table), `${t.name}.${c.column}`).toBe(true));
      expect(fkTargets(t).every((n) => names.has(n))).toBe(true);
    }
  });
  it('finds who references a table and which views read it', () => {
    const batch = referencedBy(schema, 'batch_runs');
    expect(batch).toEqual(orderedTables(schema).filter((t) => t.name !== 'batch_runs' && t.foreign_keys.some((f) => f.table === 'batch_runs')).map((t) => t.name));
    expect(batch.length).toBeGreaterThan(0);
    expect(referencedBy(schema, 'training_rows')).toEqual([]);
    expect(readByViews(schema, 'predictions')).toEqual(schema.views.filter((v) => v.reads.includes('predictions')).map((v) => v.name));
  });
  it('selects predictions by default, views by name, and nothing for an unknown name', () => {
    const d = findObject(schema, null)!;
    expect(objectName(d)).toBe(DEFAULT_OBJECT);
    expect(objectRows(d)).toBe(schema.tables.find((t) => t.name === DEFAULT_OBJECT)!.rows);
    const view = schema.views[0];
    expect(findObject(schema, view.name)).toEqual({ kind: 'view', view });
    expect(findObject(schema, 'pg_authid')).toBeNull();
  });
  it('marks PK and FK columns with the table and column a key points to', () => {
    const rows = columnRows(findObject(schema, 'predictions')!);
    const p = schema.tables.find((t) => t.name === 'predictions')!;
    expect(rows.filter((r) => r.key === 'PK').map((r) => r.name)).toEqual(p.primary_key);
    expect(rows.filter((r) => r.key === 'FK').map((r) => r.name)).toEqual(p.foreign_keys.map((f) => f.column));
    rows.filter((r) => r.key === 'FK').forEach((r) => {
      const f = p.foreign_keys.find((x) => x.column === r.name)!;
      expect(r.ref).toEqual({ table: f.table, column: f.ref_column });
    });
  });
  it('names enum columns by their type with the labels, never USER-DEFINED', () => {
    const tier = columnRows(findObject(schema, 'predictions')!).find((r) => r.name === 'risk_tier')!;
    expect(tier.type).toBe('risk_tier');
    expect(tier.enum).toEqual(['HIGH', 'MEDIUM', 'LOW', 'ONBOARDING']);
    expect(columnRows(findObject(schema, 'predictions')!).find((r) => r.name === 'prediction_id')!.enum).toBeNull();
    const all = [...schema.tables, ...schema.views].flatMap((o) => o.columns.map((c) => c.type));
    expect(all).not.toContain('USER-DEFINED');
  });
  it('the runner\'s writes sit beside the stage writers', () => {
    const t = (name: string) => schema.tables.find((x) => x.name === name)!;
    expect(t('batch_runs').runner_writes).toBe('opens_every_run');
    expect(t('pipeline_events').runner_writes).toBe('logs_every_stage');
    expect(t('predictions').runner_writes).toBeNull();
  });
  it('prints cells and reads typed ids', () => {
    expect([cellText(null), cellText(3), cellText('a'), cellText(true), cellText({ a: 1 }), cellText([1, 2])]).toEqual(['\u2014', '3', 'a', 'true', '{"a":1}', '[1,2]']);
    expect([parseId(' 4820 '), parseId('0'), parseId('-3'), parseId('4.5'), parseId('abc'), parseId('')]).toEqual([4820, null, null, null, null, null]);
  });
  it('groups an exported lineage row by the table each field comes from', () => {
    const row = read<LineageRow>(`lineage/${meta.lineage_ids[0]}.json`);
    const groups = lineageGroups(row);
    expect(groups.map((g) => g.table)).toEqual(['predictions', 'batch_runs', 'model_versions', 'customer_outcomes']);
    expect(groups.flatMap((g) => g.items.map((i) => i.key)).sort()).toEqual(Object.keys(row).sort());
    expect(lineageGroups({ prediction_id: 1, extra: 'x' }).map((g) => g.table)).toEqual(['predictions', null]);
  });
});
