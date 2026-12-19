import type { ReactNode } from 'react';
import { ApiError } from '../api/client';
import { copy } from '../copy';
import type { Resource } from '../app/useResource';
import css from './States.module.css';

export function Loading() {
  return <p className={css.loading} role="status">{copy.states.loading}</p>;
}

export function ErrorState({ error, retry }: { error: Error; retry: () => void }) {
  const detail = error instanceof ApiError && error.detail ? error.detail : error.message;
  return (
    <div className={css.error} role="alert">
      <p>{copy.states.failed(detail)}</p>
      <button type="button" data-testid="retry" className={css.retry} onClick={retry}>{copy.states.retry}</button>
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <p className={css.empty}>{children}</p>;
}

/** Loading, error with retry, empty when the body is null, else the content. */
export function Loaded<T>({ res, empty, children }: { res: Resource<T> & { retry: () => void }; empty?: ReactNode; children: (data: NonNullable<T>) => ReactNode }) {
  if (res.status === 'loading') return <Loading />;
  if (res.status === 'error') return <ErrorState error={res.error} retry={res.retry} />;
  if (res.data === null || res.data === undefined) return <Empty>{empty}</Empty>;
  return <>{children(res.data as NonNullable<T>)}</>;
}

export function MissingFiles({ paths }: { paths: string[] }) {
  if (!paths.length) return null;
  return (
    <div className={css.missing} role="note">
      <p>{copy.states.missingFiles}</p>
      <ul>{paths.map((p) => <li key={p} className="mono">{p}</li>)}</ul>
    </div>
  );
}
