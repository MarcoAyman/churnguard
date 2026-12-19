/** The screen the route names. Placeholders are replaced screen by screen (Chunks 4 to 6). */
import { copy } from '../copy';
import type { Route } from '../model/route';
import { Calls } from './Calls';
import { Monitoring } from './Monitoring';
import { Overview } from './Overview';
import { Placeholder } from './Placeholder';
import { PipelineRun } from './run/PipelineRun';
import { Training } from './Training';

export function View({ route }: { route: Route }) {
  switch (route.view) {
    case 'overview':
      return <Overview />;
    case 'run':
      return <PipelineRun route={route} />;
    case 'training':
      return <Training />;
    case 'calls':
      return <Calls />;
    case 'monitoring':
      return <Monitoring />;
    default:
      return <Placeholder title={copy.nav[route.view]} />;
  }
}
