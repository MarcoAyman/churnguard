// web/src/views/View.tsx
/** The screen the route names. Placeholders are replaced screen by screen (Chunks 4 to 6). */
import { copy } from '../copy';
import type { Route } from '../model/route';
import { Overview } from './Overview';
import { Placeholder } from './Placeholder';

export function View({ route }: { route: Route }) {
  switch (route.view) {
    case 'overview':
      return <Overview />;
    default:
      return <Placeholder title={copy.nav[route.view]} />;
  }
}
