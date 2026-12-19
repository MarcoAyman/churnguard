/** The screen the route names. */
import type { Route } from '../model/route';
import { Calls } from './Calls';
import { Database } from './Database';
import { Monitoring } from './Monitoring';
import { Overview } from './Overview';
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
    case 'db':
      return <Database object={route.object} />;
  }
}
