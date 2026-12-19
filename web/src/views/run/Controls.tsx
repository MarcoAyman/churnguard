/** Live: kind, scenario, pace, re-tune, Run <kind> (disabled while a run runs or a request waits), Replay this run
 * for a finished run, Follow live. Snapshot: the recorded run, pace (0, 1, 2, 5), Replay recorded run and
 * Follow replay. */
import { useState } from 'react';
import type { RequestsBody, RunSummary } from '../../api/types';
import { runCopy } from '../../copy/run';
import css from './PipelineRun.module.css';

export const SNAPSHOT_PACES = [0, 1, 2, 5];

function Play() {
  return <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><path d="M2 1 L12 7 L2 13 Z" fill="currentColor" /></svg>;
}

export function Controls({ live, requests, recorded, canRun, runningNow, canReplay, replaying, onRun, onReplay, onFollow }: {
  live: boolean; requests: RequestsBody | null; recorded: RunSummary[]; canRun: boolean; runningNow: boolean; canReplay: boolean; replaying: boolean;
  onRun: (r: { kind: string; scenario: string; pace_seconds: number; tune: boolean }) => void;
  onReplay: (runId: string, pace: number) => void; onFollow: () => void;
}) {
  const c = runCopy.controls;
  const [kind, setKind] = useState(requests?.kinds[0] ?? 'project');
  const [scenario, setScenario] = useState(requests?.scenarios[0] ?? 'steady');
  const [pace, setPace] = useState(live ? requests?.default_pace ?? 2 : 1);
  const [tune, setTune] = useState(false);
  const [runId, setRunId] = useState(recorded[0]?.run_id ?? '');
  const paces = live ? requests?.pace_choices ?? SNAPSHOT_PACES : SNAPSHOT_PACES;
  const tunable = kind === 'project' || kind === 'training';
  return (
    <div className={css.controls} data-testid="run-controls">
      {live && requests && (
        <>
          <label className={css.field}><span className={css.fieldLabel}>{c.kind}</span>
            <select value={kind} onChange={(e) => setKind(e.target.value)}>{requests.kinds.map((k) => <option key={k}>{k}</option>)}</select>
          </label>
          <label className={css.field}><span className={css.fieldLabel}>{c.scenario}</span>
            <select value={scenario} onChange={(e) => setScenario(e.target.value)}>{requests.scenarios.map((s) => <option key={s}>{s}</option>)}</select>
          </label>
        </>
      )}
      {!live && recorded.length > 0 && (
        <label className={css.field}><span className={css.fieldLabel}>{c.recorded}</span>
          <select value={runId} onChange={(e) => setRunId(e.target.value)}>{recorded.map((r) => <option key={r.run_id} value={r.run_id}>{r.run_id}</option>)}</select>
        </label>
      )}
      <label className={css.field}><span className={css.fieldLabel}>{c.pace}</span>
        <select value={String(pace)} onChange={(e) => setPace(Number(e.target.value))}>
          {paces.map((p) => <option key={p} value={String(p)}>{c.paceValue(p)}</option>)}
        </select>
      </label>
      {live && tunable && (
        <label className={css.check}><input type="checkbox" checked={tune} onChange={(e) => setTune(e.target.checked)} /> {c.tune}</label>
      )}
      <span className={css.spacer} />
      <div className={css.buttons}>
        <button type="button" className={css.ghost} data-testid="follow-live" onClick={onFollow}>{live ? c.follow : c.followReplay}</button>
        {live && canReplay && (
          <button type="button" className={css.ghost} aria-busy={replaying} onClick={() => onReplay('', pace)}>{c.replayRun}</button>
        )}
        {live ? (
          <button type="button" data-testid="run-button" className={css.primary} disabled={!canRun}
            onClick={() => onRun({ kind, scenario, pace_seconds: pace, tune: tune && tunable })}>
            <Play />{runningNow ? c.running : c.run(kind)}
          </button>
        ) : (
          <button type="button" data-testid="replay-button" className={css.primary} disabled={!runId}
            aria-busy={replaying} onClick={() => onReplay(runId, pace)}><Play />{c.replay}</button>
        )}
      </div>
    </div>
  );
}
