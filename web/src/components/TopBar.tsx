import type { Mode } from '../api/client';
import { copy } from '../copy';
import { href, VIEWS, type Route } from '../model/route';
import css from './TopBar.module.css';

function Logo() {
  return (
    <svg width="26" height="32" viewBox="0 0 88 112" aria-hidden="true">
      <path d="M44 0 L88 16 V52 C88 82 68 102 44 112 C20 102 0 82 0 52 V16 Z" fill="var(--coral)" />
      <path d="M22 62 L36 48 L48 58 L68 34" fill="none" stroke="var(--white)" strokeWidth="8" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx="68" cy="34" r="7" fill="var(--white)" />
    </svg>
  );
}

export function TopBar({ route, mode }: { route: Route; mode: Mode }) {
  const chip = mode.kind === 'live' ? copy.mode.live(mode.host) : copy.mode.snapshot(mode.meta.snapshot_of, mode.meta.code_version);
  const version = mode.kind === 'live' ? mode.health.model?.version : mode.meta.model_version;
  return (
    <header className={css.bar}>
      <a className={css.brand} href="#/">
        <Logo />
        <span className={css.word}>
          Churn<span className={css.accent}>Guard</span>
        </span>
      </a>
      <nav aria-label={copy.a11y.nav} className={css.nav}>
        {VIEWS.map((view) => {
          const active = route.view === view;
          return (
            <a key={view} href={href(view === 'run' ? { view, runId: null, pin: null } : view === 'db' ? { view, object: null } : { view })}
              className={active ? `${css.tab} ${css.active}` : css.tab} aria-current={active ? 'page' : undefined}>
              {copy.nav[view]}
            </a>
          );
        })}
      </nav>
      {/* One pill as drawn (cg_common.topbar): mode word, where the data comes from, then the production model. */}
      <div className={`${css.chip} ${mode.kind === 'live' ? css.live : css.snapshot}`}>
        <span data-testid="mode-chip" className={css.mode}>
          <span className={mode.kind === 'live' ? `${css.dot} cg-live` : css.dot} aria-hidden="true" />
          <span className={css.modeWord}>{chip.word}</span>
          <span>{chip.detail}</span>
        </span>
        <span data-testid="model-chip" className={css.model}>{version ? copy.mode.model(version) : copy.mode.noModel}</span>
      </div>
      {mode.kind === 'live' && mode.health.database === 'unavailable' && <p className={css.warn} role="status">{copy.mode.dbDown}</p>}
    </header>
  );
}
