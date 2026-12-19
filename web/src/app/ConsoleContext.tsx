import { createContext, useContext, useEffect, useState, type ReactNode } from 'react';
import { connect, type Client } from '../api/client';

type State = { status: 'connecting' } | { status: 'ready'; client: Client } | { status: 'error'; error: Error };
const Ctx = createContext<Client | null>(null);

export function ConsoleProvider({ children, fallback }: { children: ReactNode; fallback: (state: State) => ReactNode }) {
  const [state, setState] = useState<State>({ status: 'connecting' });
  useEffect(() => {
    let current = true;
    connect().then(
      (client) => current && setState({ status: 'ready', client }),
      (error: unknown) => current && setState({ status: 'error', error: error instanceof Error ? error : new Error(String(error)) }),
    );
    return () => {
      current = false;
    };
  }, []);
  if (state.status !== 'ready') return <>{fallback(state)}</>;
  return <Ctx.Provider value={state.client}>{children}</Ctx.Provider>;
}

/** The connected client; views render only inside ConsoleProvider once it is ready. */
export function useClient(): Client {
  const client = useContext(Ctx);
  if (!client) throw new Error('useClient outside a connected ConsoleProvider');
  return client;
}
