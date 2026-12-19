/** Monitoring and Database pages: snapshot mode against the committed bodies, live states with a mocked API. */
import { expect, test } from '@playwright/test';
import type { CohortsBody, DbSchemaBody, LineageRow, MetaBody, ModelBody, MonitoringBody, RunsBody } from '../src/api/types';
import { quietInputs, sameFileVersions, steadyApplies } from '../src/model/monitoring';
import { json, mockLive } from './live';
import { data, expectNoHorizontalScroll, open, watchErrors } from './support';

const mon = data<MonitoringBody>('monitoring.json');
const cohorts = data<CohortsBody>('cohorts.json');
const schema = data<DbSchemaBody>('db/schema.json');
const model = data<ModelBody>('model.json');
const meta = data<MetaBody>('meta.json');
const dec = (v: number, dp: number) => v.toFixed(dp);

test.describe('monitoring', () => {
  test('shows the alert, every input, the cohorts and the heartbeat from the bodies', async ({ page }) => {
    const errors = await open(page, '#/monitoring');
    const top = mon.alerts.find((a) => a.level === 'critical') ?? mon.alerts[0];
    const banner = page.getByTestId('alert-banner');
    await expect(banner).toContainText(`${top.subject} has drifted: PSI ${dec(top.value!, 3)}`);
    await expect(banner).toContainText(`rule ${top.rule}`);
    await expect(banner).toContainText(`of ${mon.drift.length} inputs`);
    const bars = page.getByTestId('psi-bars');
    for (const d of mon.drift) await expect(bars).toContainText(d.feature);
    await expect(bars).toContainText(dec(mon.drift[0].psi, 4));
    await expect(page.getByTestId('psi-history').locator('svg[role="img"]')).toHaveAttribute('aria-label', /Highest PSI per scoring run/);
    const table = page.getByTestId('cohort-table');
    for (const c of cohorts.cohorts) await expect(table).toContainText(c.as_of_date);
    const hb = page.getByTestId('heartbeat');
    await expect(hb).toContainText(`last ${mon.heartbeat.runs.length} runs`);
    await expect(hb).toContainText(mon.heartbeat.runs[0].run_id);
    await expectNoHorizontalScroll(page);
    expect(errors).toEqual([]);
  });

  test('the steady note reads plainly, the same model file is named, and each reference change says why', async ({ page }) => {
    await open(page, '#/monitoring');
    await expect(page.getByRole('heading', { level: 1 })).toBeVisible();
    await expect(page.locator('main')).toContainText(`as of ${mon.as_of_date} (simulated month)`);
    if (steadyApplies(mon.alerts)) {
      const q = quietInputs(mon.drift);
      const note = page.getByTestId('steady-note');
      await expect(note).toContainText('Expected in this simulation: the same customers age one month per file');
      const others = mon.drift.length - 1;
      await expect(note).toContainText(`${q.count === others ? 'the other' : `${q.count} of the other`} ${others} inputs stay below the warning band`);
      await expect(note).not.toContainText('out of fold');
      await expect(page.getByTestId('alert-banner').locator('details')).toContainText('out of fold');
    }
    const same = sameFileVersions(model.registry);
    if (same.length) await expect(page.getByTestId('psi-history')).toContainText('re-registered the same model file (same sha256) with corrected reference metrics');
    await expect(page.locator('main')).toContainText('switched the reference to the production scoreable rule');
  });

  test('phone: wide tables show a fade at the hidden edge and keep their first column in view', async ({ page }, info) => {
    test.skip(info.project.name !== 'phone', 'phone layout');
    await open(page, '#/monitoring');
    const table = page.getByTestId('cohort-table');
    await expect(table.locator('xpath=..')).toHaveAttribute('data-more-right', 'true');
    expect(await table.locator('tbody th[scope="row"]').first().evaluate((el) => getComputedStyle(el).position)).toBe('sticky');
    await table.evaluate((el) => { el.scrollLeft = el.scrollWidth; el.dispatchEvent(new Event('scroll')); });
    await expect(table.locator('xpath=..')).not.toHaveAttribute('data-more-right', 'true');
    await expect(page.getByTestId('heartbeat').locator('[data-more-down="true"]')).toHaveCount(1);
    await open(page, '#/');
    await expect(page.getByTestId('stage-rail')).toHaveAttribute('data-more-right', 'true');
  });

  test('draws each cohort against the reference of the model that scored it', async ({ page }) => {
    await open(page, '#/monitoring');
    const rows = page.getByTestId('cohort-table').locator('tbody tr');
    await expect(rows).toHaveCount(cohorts.cohorts.length);
    for (const [i, c] of cohorts.cohorts.entries()) {
      const row = rows.nth(i);
      await expect(row).toContainText(c.model_version!);
      await expect(row.getByRole('img', { name: /^Recall/ })).toHaveAttribute('aria-label', `Recall ${dec(c.recall!, 3)}, reference ${dec(c.ref_recall!, 3)}, warning below ${dec(c.ref_recall! - mon.bands.performance.warning_drop, 3)}`);
      await expect(row).toContainText(c.status === 'warning' ? 'WARN' : 'OK');
    }
    const ref = cohorts.cohorts[0];
    await expect(page.getByText(`${ref.ref_true_positives} of ${ref.ref_n_churned} churners`).first()).toBeVisible();
    await expect(page.getByTestId('latest-cohort')).toContainText(dec(cohorts.latest_labels!.auc_roc!, 3));
  });

  test('the runs table opens from the keyboard and the quarantine link leads to its table', async ({ page }) => {
    await open(page, '#/monitoring');
    const summary = page.getByText('The runs as a table');
    await summary.focus();
    await page.keyboard.press('Enter');
    await expect(page.getByRole('region', { name: 'Highest PSI per scoring run' })).toBeVisible();
    await page.getByRole('link', { name: /more rows? in quarantine_rows/ }).click();
    await expect(page).toHaveURL(/#\/db\/quarantine_rows$/);
    await expect(page.getByTestId('db-columns')).toHaveAttribute('data-object', 'quarantine_rows');
  });

  test('live: no scoring run yet and no graded cohort say so', async ({ page }) => {
    await mockLive(page, { '/api/monitoring': (route) => json(route, null) });
    await page.goto('./#/monitoring');
    await expect(page.getByText('No scoring run yet. Start one from Pipeline run.')).toBeVisible();
    await page.unrouteAll({ behavior: 'ignoreErrors' });
    await mockLive(page, { '/api/cohorts': (route) => json(route, { cohorts: [], latest_labels: null, waiting: [] }) });
    await page.reload();
    await expect(page.getByText('Waiting for labels: a cohort is graded once its outcome window has closed.')).toBeVisible();
    await expect(page.getByTestId('alert-banner')).toBeVisible();
  });

  test('live: a failing body offers Retry, which loads the page', async ({ page }) => {
    const errors = watchErrors(page);
    let fail = true;
    await mockLive(page, { '/api/monitoring': (route) => (fail ? json(route, { detail: 'database: DatabaseUnavailable' }, 503) : json(route, mon)) });
    await page.goto('./#/monitoring');
    await expect(page.getByRole('alert')).toContainText('database: DatabaseUnavailable');
    fail = false;
    await page.getByTestId('retry').click();
    await expect(page.getByTestId('alert-banner')).toBeVisible();
    expect(errors.filter((e) => !e.includes('503'))).toEqual([]);
  });
});

test.describe('database', () => {
  test('ten table cards, six view cards, predictions selected with its columns and the snapshot note', async ({ page }) => {
    const errors = await open(page, '#/db');
    await expect(page.getByTestId('db-table-card')).toHaveCount(schema.tables.length);
    await expect(page.getByTestId('db-view-card')).toHaveCount(schema.views.length);
    await expect(page.locator('[data-testid="db-table-card"][data-table="predictions"]')).toHaveAttribute('aria-current', 'true');
    const p = schema.tables.find((t) => t.name === 'predictions')!;
    const cols = page.getByTestId('db-columns');
    await expect(cols).toHaveAttribute('data-object', 'predictions');
    await expect(cols.locator('li')).toHaveCount(p.columns.length);
    for (const f of p.foreign_keys) await expect(cols).toContainText(`${f.table}.${f.ref_column}`);
    await expect(page.getByTestId('db-rows')).toContainText(`${p.rows.toLocaleString('en-US')} rows in predictions`);
    await expect(page.getByTestId('snapshot-note')).toHaveText('Rows are available in live mode.');
    await expect(page.getByTestId('lineage-input')).toBeVisible();
    await expectNoHorizontalScroll(page);
    expect(errors).toEqual([]);
  });

  test('a card selects its table; views and unknown names are handled', async ({ page }) => {
    await open(page, '#/db');
    await page.locator('[data-testid="db-table-card"][data-table="customers"]').click();
    await expect(page).toHaveURL(/#\/db\/customers$/);
    const c = schema.tables.find((t) => t.name === 'customers')!;
    await expect(page.getByTestId('db-columns')).toHaveAttribute('data-object', 'customers');
    await expect(page.getByTestId('db-columns').locator('li')).toHaveCount(c.columns.length);
    await expect(page.getByTestId('lineage-input')).toHaveCount(0);
    const view = schema.views[0];
    await page.locator(`[data-testid="db-view-card"][data-view="${view.name}"]`).click();
    await expect(page.getByTestId('db-columns')).toContainText(view.reads[0]);
    await page.goto('./#/db/nope');
    await expect(page.getByText('There is no table or view called nope.')).toBeVisible();
  });

  test('hovering a foreign-key chip highlights the table it points to', async ({ page }) => {
    await open(page, '#/db');
    const target = page.locator('[data-testid="db-table-card"][data-table="customers"]');
    await expect(target).not.toHaveAttribute('data-highlight', 'true');
    await page.locator('[data-testid="db-table-card"][data-table="predictions"]').getByText('customer_id \u2192 customers').hover();
    await expect(target).toHaveAttribute('data-highlight', 'true');
  });

  test('snapshot lineage: exported ids resolve, other ids say why, typing works from the keyboard', async ({ page }) => {
    await open(page, '#/db/predictions');
    const id = meta.lineage_ids[0];
    const row = data<LineageRow>(`lineage/${id}.json`);
    const input = page.getByTestId('lineage-input');
    await input.focus();
    await page.keyboard.type(String(id));
    await page.keyboard.press('Enter');
    const result = page.getByTestId('lineage-result');
    await expect(result).toHaveAttribute('data-found', 'true');
    await expect(result).toContainText(String(row.customer_id));
    await expect(result).toContainText(String(row.model_version));
    await input.fill('1');
    await page.keyboard.press('Enter');
    await expect(result).toContainText(`not in this snapshot`);
    await input.fill('abc');
    await page.keyboard.press('Enter');
    await expect(page.getByText('Type a prediction id: a whole number above 0.')).toBeVisible();
    await page.getByRole('button', { name: String(meta.lineage_ids[1]) }).click();
    await expect(result).toHaveAttribute('data-found', 'true');
  });

  test('live rows: a row limit and a run filter over a scrollable table', async ({ page }) => {
    const runs = data<RunsBody>('runs.json');
    const asked: string[] = [];
    const body = (limit: number, run: string | null) => ({
      object: 'predictions', total: 5413, limit, run, columns: ['prediction_id', 'customer_id', 'risk_tier'],
      rows: [[4820, '0aa5-0-50170', 'HIGH'], [4885, '0aa5-0-50171', 'MEDIUM']],
    });
    await mockLive(page, {
      '/api/runs': (route) => json(route, runs),
      '/api/db/predictions': (route, url) => {
        asked.push(url.search);
        return json(route, body(Number(url.searchParams.get('limit')), url.searchParams.get('run')));
      },
      '/api/lineage/4820': (route) => json(route, data(`lineage/4820.json`)),
      '/api/lineage/999': (route) => json(route, { detail: 'unknown prediction' }, 404),
    });
    await page.goto('./#/db/predictions');
    const rows = page.getByTestId('db-rows');
    await expect(rows).toContainText('2 of 5,413 rows');
    await expect(rows.locator('tbody tr')).toHaveCount(2);
    await expect(page.getByTestId('snapshot-note')).toHaveCount(0);
    expect(asked[0]).toBe('?limit=1000');
    await rows.getByLabel('Row limit').selectOption('100');
    await expect.poll(() => asked.at(-1)).toBe('?limit=100');
    const run = runs.runs.find((r) => r.run_type === 'scoring')!;
    await rows.getByLabel('Run').selectOption(run.batch_run_id);
    await expect.poll(() => asked.at(-1)).toBe(`?limit=100&run=${run.batch_run_id}`);
    const input = page.getByTestId('lineage-input');
    await input.fill('999');
    await page.keyboard.press('Enter');
    await expect(page.getByTestId('lineage-result')).toHaveText('No prediction has the id 999.');
    await input.fill('4820');
    await page.getByRole('button', { name: 'Look up' }).click();
    await expect(page.getByTestId('lineage-result')).toHaveAttribute('data-found', 'true');
  });

  test('live rows on a view have no run filter', async ({ page }) => {
    await mockLive(page, {
      '/api/db/v_churn_trend': (route, url) => json(route, { object: 'v_churn_trend', total: 9, limit: Number(url.searchParams.get('limit')), run: null, columns: ['run_id'], rows: [['a'], ['b']] }),
    });
    await page.goto('./#/db/v_churn_trend');
    const rows = page.getByTestId('db-rows');
    await expect(rows).toContainText('2 of 9 rows');
    await expect(rows.getByLabel('Run')).toHaveCount(0);
    await expect(rows).toContainText('no run column to filter on');
  });
});
