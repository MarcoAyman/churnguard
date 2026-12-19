import { describe, expect, it } from 'vitest';
import type { Pane, ReplayBody, RunDetail } from '../api/types';
import { followStage, pickDrawer, pinOf } from './follow';
import { requestNotice, statusLine } from './notice';
import { checkText, paneLines, parseBands, splitLine, squash } from './paneLines';
import { STAGE_EDGE_MS, replayDelays, replayInstant } from './replay';
import { EMPTY_RUN, finalPanes, runReducer } from './runState';

const pane = (n: number, state: Pane['state'], extra: Partial<Pane> = {}): Pane => ({
  name: `stage${n}-x`, number: n, state, run_id: 'r1', duration_ms: null, duration_text: null, steps: [], inputs: [],
  measures: [], decisions: [], outputs: [], handoff: [], warnings: [], error: null, blocked_by: null, will_read: [],
  will_write: [], ...extra,
});
const detail = (status: RunDetail['status'], stages: Pane[]): RunDetail =>
  ({ run: { run_id: 'r1' }, kind: 'project', status, failed: null, linked: {}, stages, labels: null, drawers: {} }) as unknown as RunDetail;

describe('runReducer', () => {
  it('a poll result replaces the state', () => {
    const s = runReducer(EMPTY_RUN, { type: 'detail', detail: detail('running', [pane(0, 'RUNNING')]) });
    expect(s).toMatchObject({ runId: 'r1', status: 'running', stages: [{ state: 'RUNNING' }], replay: null });
  });
  it('replay frames replace one pane each and end in the final panes', () => {
    const body = {
      run_id: 'r1', initial: [pane(0, 'WAITING'), pane(1, 'WAITING')], final_status: 'completed', labels: null,
      frames: [
        { t_ms: 0, event: { kind: 'stage_start' }, pane: pane(0, 'RUNNING') },
        { t_ms: 5, event: { kind: 'stage_end' }, pane: pane(0, 'OK') },
        { t_ms: 9, event: null, pane: pane(1, 'BLOCKED') },
      ],
    } as unknown as ReplayBody;
    let s = runReducer(EMPTY_RUN, { type: 'replay-start', body });
    expect(s.replay).toEqual({ at: 0, total: 3 });
    s = runReducer(s, { type: 'frame', frame: body.frames[0] });
    expect(s.stages.map((p) => p.state)).toEqual(['RUNNING', 'WAITING']);
    expect(runReducer(s, { type: 'replay-end', body })).toMatchObject({ status: 'completed', replay: null });
    expect(finalPanes(body).map((p) => p.state)).toEqual(['OK', 'BLOCKED']);
  });
});

describe('follow rule', () => {
  it('follows RUNNING, then FAILED, then the next WAITING after a finished stage, then the last finished', () => {
    expect(followStage([pane(0, 'OK'), pane(1, 'RUNNING'), pane(2, 'WAITING')])?.number).toBe(1);
    expect(followStage([pane(0, 'OK'), pane(1, 'FAILED'), pane(2, 'BLOCKED')])?.number).toBe(1);
    expect(followStage([pane(0, 'OK'), pane(1, 'WAITING')])?.number).toBe(1);
    expect(followStage([pane(0, 'OK'), pane(1, 'WARN')])?.number).toBe(1);
    expect(followStage([pane(0, 'WAITING'), pane(1, 'WAITING')])?.number).toBe(0);
    expect(followStage([])).toBeNull();
  });
  it('a pin names the run and the stage; labels panes can be pinned', () => {
    const stages = [pane(7, 'OK'), pane(8, 'OK')];
    const labels = [pane(7, 'OK', { run_id: 'l1' })];
    expect(pickDrawer(stages, labels, { runId: 'l1', stage: 'stage7-x' })).toMatchObject({ strip: 'labels', pane: { run_id: 'l1' } });
    expect(pickDrawer(stages, labels, { runId: 'r1', stage: 'stage7-x' })).toMatchObject({ strip: 'stages' });
    expect(pickDrawer(stages, labels, null)?.pane.number).toBe(8);
    expect(pinOf(pane(3, 'WAITING', { run_id: null }))).toEqual({ runId: '-', stage: 'stage3-x' });
  });
});

describe('notices and the status line', () => {
  it('says what a waiting request means', () => {
    expect(requestNotice(null, false, 10)).toBeNull();
    expect(requestNotice(4, false, 10)).toBe('Requested. Waiting for the watcher to start it.');
    expect(requestNotice(30, true, 10)).toBe('Request queued behind the running run');
    expect(requestNotice(30, false, 10)).toBe('Watcher not responding. Start it: make up');
  });
  it('says where the run is', () => {
    const running = runReducer(EMPTY_RUN, { type: 'detail', detail: detail('running', [pane(0, 'OK'), pane(1, 'RUNNING')]) });
    expect(statusLine(running)).toEqual({ word: 'RUNNING', where: 'at stage1-x' });
    const done = runReducer(EMPTY_RUN, {
      type: 'detail',
      detail: detail('completed', [pane(8, 'OK', { steps: [{ name: 'finish', status: 'ok', detail: 'exit code 2:  alerts raised' }] })]),
    });
    expect(statusLine(done)).toEqual({ word: 'COMPLETED', where: 'exit code 2: alerts raised' });
    const failed = { ...detail('failed', [pane(5, 'FAILED')]), failed: { stage: 'stage5-x', step: 'golden_check', message: 'metrics differ' } };
    expect(statusLine(runReducer(EMPTY_RUN, { type: 'detail', detail: failed }))).toEqual({ word: 'FAILED', where: 'stage5-x failed at golden_check: metrics differ' });
    expect(statusLine(EMPTY_RUN)).toBeNull();
  });
});

describe('replay schedule', () => {
  it('waits the pace before each step frame and a short edge before stage frames', () => {
    const frames = [{ event: { kind: 'stage_start' } }, { event: { kind: 'step' } }, { event: null }] as never;
    expect(replayDelays(frames, 2)).toEqual([STAGE_EDGE_MS, 2000, STAGE_EDGE_MS]);
    expect(replayInstant(0, false)).toBe(true);
    expect(replayInstant(1, true)).toBe(true);
    expect(replayInstant(1, false)).toBe(false);
  });
});

describe('pane lines (Pipeline.dc.html line model)', () => {
  it('splits terminal lines on runs of spaces', () => {
    expect(splitLine('landing/incoming/c.csv 676 x 19     sha256 7310...   from the landing folder')).toEqual({
      text: 'landing/incoming/c.csv 676 x 19', rest: ['sha256 7310...', 'from the landing folder'],
    });
    expect(squash('c.csv   676 rows   sha256 7310...')).toBe('c.csv · 676 rows · sha256 7310...');
  });
  it('WAITING shows the contract dimmed', () => {
    const lines = paneLines(pane(6, 'WAITING', { will_read: ['a', 'b'], will_write: ['w1', 'w2', 'w3', 'w4', 'w5'] }));
    expect(lines.map((l) => [l.group, l.text, l.tone])).toEqual([
      ['WILL READ', 'a', 'dim'], ['WILL READ', 'b', 'dim'], ['WILL WRITE', 'w1', 'dim'], ['WILL WRITE', 'w2', 'dim'],
      ['WILL WRITE', 'w3', 'dim'], ['WILL WRITE', 'w4', 'dim'],
    ]);
  });
  it('RUNNING shows two inputs and the steps with ok, >> and ..', () => {
    const steps = [
      { name: 'land', status: 'ok', detail: '676 rows' }, { name: 'validate', status: 'pending', detail: '' },
      { name: 'load', status: 'pending', detail: '' },
    ];
    const lines = paneLines(pane(6, 'RUNNING', { inputs: ['i1   from x', 'i2', 'i3'], steps }));
    expect(lines.map((l) => [l.group, l.mark, l.text, l.right])).toEqual([
      ['INPUT', '', 'i1', ''], ['INPUT', '', 'i2', ''], ['STEPS', 'ok', 'land', ''], ['STEPS', '>>', 'validate', 'running'],
      ['STEPS', '..', 'load', ''],
    ]);
  });
  it('RUNNING before the stage recorded its inputs shows the first two it will read', () => {
    const lines = paneLines(pane(4, 'RUNNING', { will_read: ['w1', 'w2', 'w3'], steps: [{ name: 'fit', status: 'pending', detail: '' }] }));
    expect(lines.map((l) => [l.group, l.text, l.tone])).toEqual([['INPUT', 'w1', 'text'], ['INPUT', 'w2', 'text'], ['STEPS', 'fit', 'text']]);
  });
  it('finished shows INPUT, MEASURE (5), WARN, OUTPUT (3) without the stage prefix, NEXT', () => {
    const p = pane(1, 'WARN', {
      name: 'stage1-data_cleaning', inputs: ['stage0-ingest/raw.parquet   5,630 x 20   sha256 db70...'],
      measures: ['a', 'b', 'c', 'd', 'e', 'f'].map((k, i) => ({ key: `m_${k}`, text: String(i) })),
      warnings: ['leak: 4,159 copies removed'],
      outputs: ['stage1-data_cleaning/clean.parquet   1,471 x 20   sha256 aa..', 'training_rows +1,471 rows', 'x', 'y'],
      handoff: ['stage2-eda reads training_rows'],
    });
    const lines = paneLines(p);
    expect(lines.filter((l) => l.group === 'MEASURE').map((l) => `${l.text}=${l.right}`)).toEqual(['m a=0', 'm b=1', 'm c=2', 'm d=3', 'm e=4']);
    expect(lines.find((l) => l.group === 'INPUT')).toMatchObject({ text: 'stage0-ingest/raw.parquet', right: '5,630 x 20' });
    expect(lines.find((l) => l.group === 'WARN')).toMatchObject({ mark: '!', tone: 'amber' });
    expect(lines.filter((l) => l.group === 'OUTPUT').map((l) => l.text)).toEqual(['clean.parquet', 'training_rows +1,471 rows', 'x']);
    expect(lines.at(-1)).toMatchObject({ group: 'NEXT', text: 'stage2-eda reads training_rows', tone: 'teal' });
  });
  it('BLOCKED and NOT IN RUN show one dim line; FAILED shows the error', () => {
    expect(paneLines(pane(6, 'BLOCKED', { blocked_by: 'stage5-x' }))).toEqual([
      { group: '', mark: '', text: 'did not start: stage5-x failed', right: '', tone: 'dim', markTone: 'dim' },
    ]);
    expect(paneLines(pane(6, 'NOT IN RUN'))[0].text).toBe('the run ended without starting it: nothing read or written');
    expect(paneLines(pane(5, 'FAILED', { error: 'golden check failed' })).find((l) => l.group === 'ERROR')).toMatchObject({ tone: 'coral' });
  });
  it('reads the PSI bands from the stage 7 decision evidence', () => {
    expect(parseBands("psi {'warning': 0.1, 'critical': 0.2}")).toEqual({ warning: 0.1, critical: 0.2 });
    expect(parseBands('psi warning 0.1, critical 0.2')).toEqual({ warning: 0.1, critical: 0.2 });
    expect(parseBands(null)).toBeNull();
  });
  it('prints a check as its value, with the expected value only when the manifest names one', () => {
    expect(checkText({ value: '0', expected: '0' })).toBe('0 (expected 0)');
    expect(checkText({ value: '8', expected: '\u2014' })).toBe('8');
    expect(checkText({ value: '8', expected: null })).toBe('8');
    expect(checkText({ value: '8', expected: '' })).toBe('8');
  });
});
