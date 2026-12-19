/** The console shell: skip link, top bar, Stage Line, and the view the hash names. */
import { useEffect, useRef } from 'react';
import { TopBar } from '../components/TopBar';
import { StageRail } from '../components/StageRail';
import { ErrorState, Loading } from '../components/States';
import { copy } from '../copy';
import { LIT } from '../model/stages';
import { Placeholder } from '../views/Placeholder';
import css from './App.module.css';
import { ConsoleProvider, useClient } from './ConsoleContext';
import { useRoute } from './useRoute';

function Shell() {
  const client = useClient();
  const route = useRoute();
  const main = useRef<HTMLElement>(null);
  const first = useRef(true);
  useEffect(() => {
    document.title = `${copy.nav[route.view]} · ${copy.brand}`;
    if (first.current) {
      first.current = false;
      return;
    }
    main.current?.focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }, [route.view]);
  return (
    <>
      <a className={css.skip} href="#main" onClick={(e) => { e.preventDefault(); main.current?.focus(); }}>
        {copy.a11y.skip}
      </a>
      <div className={css.frame}>
        <TopBar route={route} mode={client.mode} />
        <StageRail lit={LIT[route.view]} />
        <main id="main" ref={main} tabIndex={-1} className={`${css.main} cg-in`} key={route.view}>
          <Placeholder title={copy.nav[route.view]} />
        </main>
        <footer className={css.footer}>{copy.footer}</footer>
      </div>
    </>
  );
}

export function App() {
  return (
    <ConsoleProvider
      fallback={(state) => (
        <div className={css.frame}>
          {state.status === 'connecting' ? <Loading /> : <ErrorState error={new Error(copy.states.noBackend)} retry={() => window.location.reload()} />}
        </div>
      )}
    >
      <Shell />
    </ConsoleProvider>
  );
}
