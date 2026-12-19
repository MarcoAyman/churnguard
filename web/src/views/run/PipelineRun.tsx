/** Pipeline run design: run line, controls, notice, state rail, 3 x 3 panes, labels strip, drawer. */
import type { ReactNode } from 'react';
import { useClient } from '../../app/ConsoleContext';
import type { Pane as PaneBody } from '../../api/types';
import { Chip } from '../../components/Chip';
import { Pane } from '../../components/run/Pane';
import { Drawer } from '../../components/run/Drawer';
import { PaneRail } from '../../components/run/PaneRail';
import { Empty, ErrorState, Loading } from '../../components/States';
import { runCopy } from '../../copy/run';
import { drawerKey, pickDrawer, pinOf } from '../../model/follow';
import { requestNotice, statusLine } from '../../model/notice';
import { href, type Route } from '../../model/route';
import { Controls } from './Controls';
import css from './PipelineRun.module.css';
import { useRun } from './useRun';

function Head({ children }: { children?: ReactNode }) {
  return (
    <div className={css.head}>
      <div className={css.titles}>
        <div className={css.eyebrow}>{runCopy.eyebrow}</div>
        <h1 className={css.h1} data-testid="page-title">{runCopy.title}</h1>
      </div>
      {children}
    </div>
  );
}

export function PipelineRun({ route }: { route: Extract<Route, { view: 'run' }> }) {
  const client = useClient();
  const live = client.mode.kind === 'live';
  const run = useRun(route.runId);
  const { view, runs, requests } = run;
  if (run.error) return <><Head /><ErrorState error={run.error} retry={run.retry} /></>;
  if (!runs || !run.ready) return <><Head /><Loading /></>;
  if (!view.runId) return <><Head /><Empty>{runCopy.none}</Empty></>;

  const go = (pin: ReturnType<typeof pinOf> | null) => { window.location.hash = href({ view: 'run', runId: view.runId, pin }); };
  const picked = pickDrawer(view.stages, view.labels, route.pin);
  const status = statusLine(view);
  const pendingAge = requests?.pending_age_seconds ?? null;
  const runningNow = view.status === 'running' && !view.replay;
  const notice = run.notice ?? requestNotice(pendingAge, runs.running !== null, requests?.watcher_timeout_seconds ?? 10);
  const canRun = live && !run.waiting && runs.running === null && pendingAge === null && !view.replay;
  const kind = view.detail?.kind ?? 'project';
  const onPick = (p: PaneBody) => go(pinOf(p));
  const projectRun = client.mode.kind === 'snapshot' ? client.mode.meta.project_run_id : null;
  const recorded = runs.runs.filter((r) => r.run_id === projectRun);
  const labelsRun = view.labels?.[0]?.run_id ?? view.detail?.linked.labels ?? null;

  return (
    <>
      <Head>
        <p className={css.runLine} data-testid="run-status">
          <span>{runCopy.kind(kind)}</span>
          <span className={css.runId}>{view.runId}</span>
          {status && <Chip word={status.word} live={status.word === 'RUNNING'} />}
          {status?.where && <span>{status.where}</span>}
        </p>
      </Head>
      <Controls live={live} requests={requests} recorded={recorded} canRun={canRun} runningNow={runningNow}
        canReplay={live && !runningNow} replaying={view.replay !== null}
        onRun={(r) => run.submit(r)} onReplay={(id, pace) => run.replay(id || view.runId!, pace)} onFollow={() => go(null)} />
      {notice && <p className={css.notice} role="status" data-testid="run-notice">{notice}</p>}
      <div className={css.rail}><PaneRail panes={view.stages} /></div>
      <div className={css.grid}>
        {view.stages.map((p) => (
          <Pane key={p.name} pane={p} onPick={onPick} selected={picked?.strip === 'stages' && picked.pane.name === p.name} />
        ))}
      </div>
      {view.labels && (
        <div className={css.labels} data-testid="labels-strip">
          <h2 className={css.labelsTitle}>
            <span>{runCopy.labels}</span>
            {labelsRun && <span className={css.labelsId}>{labelsRun}</span>}
          </h2>
          <div className={css.grid}>
            {view.labels.map((p) => (
              <Pane key={`l-${p.name}`} pane={p} onPick={onPick} compact selected={picked?.strip === 'labels' && picked.pane.name === p.name} />
            ))}
          </div>
        </div>
      )}
      {picked && (
        <Drawer pane={picked.pane} drawer={view.detail?.drawers[drawerKey(picked.pane)] ?? null}
          live={live && runningNow} replaying={view.replay !== null} pinned={route.pin !== null} />
      )}
    </>
  );
}
