/** The run page's data: the run list, the selected run's detail (polled while it runs, live mode), the request
 * file's age, Run project (POST, then wait for the new run), and replay of a finished run.
 *
 * The run shown is the route's run, else the list's default. Loading is keyed on that resolved id, so pinning a
 * pane (which writes the default id into the route) neither reloads the run nor stops a replay in progress. */
import { useCallback, useEffect, useReducer, useRef, useState } from 'react';
import { useClient } from '../../app/ConsoleContext';
import { useReducedMotion } from '../../app/useReducedMotion';
import { pollRun, waitForRun } from '../../api/poll';
import type { RequestsBody, RunRequest, RunsBody } from '../../api/types';
import { copy } from '../../copy';
import { runCopy } from '../../copy/run';
import { STAGE_EDGE_MS, replayDelays, replayInstant } from '../../model/replay';
import { href } from '../../model/route';
import { EMPTY_RUN, runReducer } from '../../model/runState';

const isAbort = (e: unknown) => e instanceof DOMException && e.name === 'AbortError';
const asError = (e: unknown) => (e instanceof Error ? e : new Error(String(e)));

export function useRun(routeRunId: string | null) {
  const client = useClient();
  const reduced = useReducedMotion();
  const [view, dispatch] = useReducer(runReducer, EMPTY_RUN);
  const [runs, setRuns] = useState<RunsBody | null>(null);
  const [requests, setRequests] = useState<RequestsBody | null>(null);
  const [ready, setReady] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [waiting, setWaiting] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const work = useRef<AbortController | null>(null);
  const timers = useRef<number[]>([]);

  const stop = useCallback(() => {
    work.current?.abort();
    work.current = null;
    timers.current.forEach((t) => window.clearTimeout(t));
    timers.current = [];
  }, []);
  const begin = useCallback(() => {
    stop();
    const ctrl = new AbortController();
    work.current = ctrl;
    return ctrl;
  }, [stop]);

  // The run list (once, and again on Retry).
  useEffect(() => {
    let current = true;
    setError(null);
    client.runs().then(
      (list) => current && setRuns(list),
      (e: unknown) => current && setError(asError(e)),
    );
    return () => {
      current = false;
    };
  }, [client, attempt]);

  // The shown run: its detail, then live polling while it runs or a request waits.
  const target = routeRunId ?? runs?.default ?? null;
  const listed = runs !== null;
  useEffect(() => {
    if (!listed) return undefined;
    if (!target) {
      dispatch({ type: 'clear' });
      setReady(true);
      return undefined;
    }
    const ctrl = begin();
    (async () => {
      const pending = await client.requests();
      const detail = await client.run(target);
      if (ctrl.signal.aborted) return;
      setRequests(pending);
      dispatch({ type: 'detail', detail });
      setReady(true);
      if (client.mode.kind === 'live' && (detail.status === 'running' || pending?.pending_age_seconds != null)) {
        await pollRun(client, target, (d, r) => { dispatch({ type: 'detail', detail: d }); setRequests(r); }, { signal: ctrl.signal });
        const list = await client.runs();
        if (!ctrl.signal.aborted) setRuns(list);
      }
    })().catch((e) => { if (!isAbort(e)) setError(asError(e)); });
    return stop;
  }, [client, target, listed, attempt, begin, stop]);

  const submit = useCallback(async (request: RunRequest) => {
    setNotice(null);
    const res = await client.submitRun(request);
    if (!res.ok) {
      setNotice(res.status === 409 ? runCopy.notices.conflict(res.detail) : copy.states.failed(res.detail || `HTTP ${res.status}`));
      return;
    }
    const ctrl = begin();
    setWaiting(true);
    const known = new Set((runs?.runs ?? []).map((r) => r.run_id));
    try {
      const fresh = await waitForRun(client, known, (list, r) => { setRuns(list); setRequests(r); }, { signal: ctrl.signal });
      if (fresh) window.location.hash = href({ view: 'run', runId: fresh, pin: null });
      else setNotice(runCopy.notices.refused);
    } catch (e) {
      if (!isAbort(e)) setError(asError(e));
    } finally {
      setWaiting(false);
    }
  }, [client, runs, begin]);

  const replay = useCallback(async (runId: string, paceSeconds: number) => {
    const ctrl = begin();
    try {
      const body = await client.replay(runId);
      if (ctrl.signal.aborted) return;
      if (replayInstant(paceSeconds, reduced)) return dispatch({ type: 'replay-end', body });
      dispatch({ type: 'replay-start', body });
      const delays = replayDelays(body.frames, paceSeconds);
      let at = 0;
      body.frames.forEach((frame, i) => {
        at += delays[i];
        timers.current.push(window.setTimeout(() => dispatch({ type: 'frame', frame }), at));
      });
      timers.current.push(window.setTimeout(() => dispatch({ type: 'replay-end', body }), at + STAGE_EDGE_MS));
    } catch (e) {
      if (!isAbort(e)) setError(asError(e));
    }
  }, [client, reduced, begin]);

  const retry = useCallback(() => {
    setReady(false);
    setAttempt((n) => n + 1);
  }, []);

  return { view, runs, requests, ready, error, notice, waiting, submit, replay, retry };
}
