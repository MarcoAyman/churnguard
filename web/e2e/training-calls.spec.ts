// web/e2e/training-calls.spec.ts
import { readFileSync } from 'node:fs';
import { expect, test } from '@playwright/test';
import type { EdaBody, ModelBody, RiskBody, TrainingBody, TrendBody } from '../src/api/types';
import { trendFacts } from '../src/model/calls';
import { fmtDec, fmtEur, fmtInt, fmtP } from '../src/model/format';
import { engineeredRows, shapBars, shortRun } from '../src/model/training';
import { json, mockLive } from './live';
import { data, expectNoHorizontalScroll, open, tabTo, watchErrors } from './support';

const training = data<TrainingBody>('training.json');
const eda = data<EdaBody>('eda.json');
const risk = data<RiskBody>('risk.json');
const trend = data<TrendBody>('trend.json');
const model = data<ModelBody>('model.json');
/** call rows: table rows on a wide screen, stacked cards on a phone */
const CALL_ROWS = 'tbody tr, :scope > li';

test.describe('training story', () => {
  test('five numbered sections from the production model\'s run, no errors, no sideways scroll', async ({ page }) => {
    const errors = await open(page, '#/training');
    const sections = page.getByTestId('training-section');
    await expect(sections).toHaveCount(5);
    for (let n = 1; n <= 5; n += 1) await expect(sections.nth(n - 1)).toHaveAttribute('data-n', String(n));
    await expect(page.getByTestId('page-title')).toHaveText('How the model was built, one decision at a time.');
    await expect(page.getByText(`run ${training.run_id}`)).toBeVisible();
    await expect(page.getByText(`This is run ${shortRun(training.run_id)}`)).toBeVisible();
    await expectNoHorizontalScroll(page);
    expect(errors).toEqual([]);
  });

  test('cleaning and exploration show the leak, the tests and every tenure row', async ({ page }) => {
    await open(page, '#/training');
    const s1 = page.locator('[data-testid="training-section"][data-n="1"]');
    await expect(s1).toContainText(fmtInt(Number(training.cleaning.metrics.copies_removed)));
    await expect(s1).toContainText(fmtInt(Number(training.cleaning.metrics.rows_out)));
    const s2 = page.locator('[data-testid="training-section"][data-n="2"]');
    await expect(s2).toContainText(`V of ${fmtDec(eda.cramers_v_rule, 2)} or more`);
    for (const seg of eda.tenure_segments) await expect(s2).toContainText(`${seg.tenure_from} to ${seg.tenure_to} months`);
    await expect(s2).toContainText('tenure unknown');
    await expect(s2).toContainText(`${fmtInt(eda.tenure_unknown!.churned)} of ${fmtInt(eda.tenure_unknown!.n)}`);
    await expect(s2).toContainText(`${fmtInt(eda.tenure0.churned)} of ${fmtInt(eda.tenure0.n)} churned`);
  });

  test('features name the constant and the not-significant ones openly', async ({ page }) => {
    await open(page, '#/training');
    const s3 = page.locator('[data-testid="training-section"][data-n="3"]');
    const rows = engineeredRows(training);
    await expect(s3.locator('tbody tr')).toHaveCount(rows.length);
    await expect(s3).toContainText('constant on train');
    await expect(s3).toContainText('not significant (p');
    // a not-significant feature's signal cell names the test result, not the word "negligible"
    for (const r of rows.filter((x) => x.notSignificant)) {
      const cell = s3.locator('tbody tr').filter({ hasText: r.feature }).getByTestId('not-significant');
      await expect(cell).toHaveText(`not significant (p ${fmtP(r.p)})`);
      await expect(s3.locator('tbody tr').filter({ hasText: r.feature })).not.toContainText('negligible');
    }
  });

  test('training draws the threshold curve with its marks and labels the engineered SHAP bars', async ({ page }) => {
    await open(page, '#/training');
    const th = training.model.thresholds!;
    const curve = page.getByTestId('threshold-curve');
    await expect(curve.locator('svg')).toHaveAttribute('aria-label', new RegExp(`threshold ${fmtDec(th.decision_threshold, 4)}`));
    await expect(curve).toContainText(`threshold ${fmtDec(th.decision_threshold, 4)}`);
    await expect(curve).toContainText(`floor ${fmtDec(th.medium_floor, 4)}`);
    const bars = shapBars(training);
    await expect(page.getByTestId('shap-bars').locator('li')).toHaveCount(bars.length);
    await expect(page.getByTestId('shap-bars').locator('li[data-engineered="true"]')).toHaveCount(bars.filter((b) => b.engineered).length);
    await expect(page.locator('[data-testid="training-section"][data-n="4"]')).toContainText(training.model.mlflow!.run_id);
  });

  test('gates, the test-set shortfall, cost and the registry stage now', async ({ page }) => {
    await open(page, '#/training');
    const s5 = page.locator('[data-testid="training-section"][data-n="5"]');
    await expect(s5.getByText('PASS', { exact: true })).toHaveCount(training.registry.gates!.gates.filter((g) => g.passed).length);
    await expect(s5).toContainText('MISSED');
    await expect(s5).toContainText(`${fmtInt(training.registry.sets.test!.true_positives)} of ${fmtInt(training.registry.sets.test!.n_churned)} churners`);
    await expect(s5).toContainText(fmtEur(training.registry.sets.test!.cost_eur));
    await expect(s5).toContainText(`in ${training.registry.stage_now} now`);
    await expect(s5.locator('tbody tr')).toHaveCount(4);
    // the production run predates the pinned golden file; the Run project that re-trained the version speaks for it
    const rep = training.registry.golden_reproduced;
    const golden = page.getByTestId('golden-check');
    if (training.registry.golden.status === 'no_golden' && rep) {
      await expect(golden).toHaveAttribute('data-kind', 'reproduced');
      await expect(golden).toContainText(rep.failed ? 'MISMATCH' : 'MATCH');
      await expect(golden).toContainText(`re-trained ${training.model_version}`);
      await expect(golden).toContainText(`${shortRun(rep.run_id)}`);
      await expect(golden).toContainText(`${fmtInt(rep.compared)} pinned golden values`);
    } else {
      await expect(golden).toHaveAttribute('data-kind', 'own');
    }
  });

  test('the wide tables are reachable from the keyboard', async ({ page }) => {
    await open(page, '#/training');
    await tabTo(page, page.getByRole('region', { name: 'Numeric tests, strongest effect first' }));
  });
});

test.describe('who to call', () => {
  test('KPIs, the call table and the side cards, no errors, no sideways scroll', async ({ page }) => {
    const errors = await open(page, '#/calls');
    const kpis = page.getByTestId('calls-kpis');
    await expect(kpis).toContainText(`probability ${fmtDec(risk.threshold, 4)} or more`);
    await expect(kpis).toContainText(`below ${fmtDec(risk.medium_floor, 4)}`);
    for (const n of [risk.tiers.HIGH, risk.tiers.MEDIUM, risk.tiers.LOW, risk.tiers.ONBOARDING]) await expect(kpis).toContainText(fmtInt(n));
    await expect(kpis).toContainText(fmtInt(risk.call_list_total.expected_loss_eur));
    await expect(kpis).toContainText(`${fmtInt(risk.loss_per_customer_eur)} EUR (assumption)`);
    await expect(page.getByTestId('call-table').locator(CALL_ROWS)).toHaveCount(8);
    await expect(page.getByText(/^Simulated customers: the monthly files redraw the held-out customers/)).toBeVisible();
    const t = model.production!.metrics.test!;
    await expect(page.getByTestId('call-flags')).toContainText(`were real churners (${fmtInt(t.true_positives)} of ${fmtInt(t.flagged)})`);
    // the reasons and the action stay visible on a phone too (cards there)
    await expect(page.getByTestId('call-table').getByText(risk.call_list[0].action).first()).toBeVisible();
    await expect(page.getByTestId('call-table').getByText(risk.call_list[0].reasons[0]).first()).toBeVisible();
    await expect(page.getByText(`${fmtInt(eda.tenure0.churned)} of ${fmtInt(eda.tenure0.n)} customers with zero tenure`)).toBeVisible();
    await expectNoHorizontalScroll(page);
    expect(errors).toEqual([]);
  });

  test('show all opens the whole call list and closes it again', async ({ page }) => {
    await open(page, '#/calls');
    const rows = page.getByTestId('call-table').locator(CALL_ROWS);
    const more = page.getByRole('button', { name: `Show all ${risk.call_list.length}` });
    await tabTo(page, more);
    await page.keyboard.press('Enter');
    await expect(rows).toHaveCount(risk.call_list.length);
    await expect(page.getByRole('button', { name: 'Show the first 8' })).toHaveAttribute('aria-expanded', 'true');
    await page.getByRole('button', { name: 'Show the first 8' }).click();
    await expect(rows).toHaveCount(8);
  });

  test('the CSV is built in the browser from the call list (snapshot mode)', async ({ page }) => {
    await open(page, '#/calls');
    const button = page.getByTestId('call-csv');
    await expect(button).toContainText(`${fmtInt(risk.call_list.length)} rows`);
    await tabTo(page, button);
    const [download] = await Promise.all([page.waitForEvent('download'), page.keyboard.press('Enter')]);
    expect(download.suggestedFilename()).toBe(`churnguard_call_list_${risk.as_of_date}.csv`);
    const text = readFileSync(await download.path(), 'utf-8');
    const lines = text.trim().split('\r\n');
    expect(lines[0]).toBe('rank,customer_id,probability,tier,reason_1,reason_2,reason_3,rule_id,action,channel,owner,expected_loss_eur,cost_eur');
    expect(lines).toHaveLength(risk.call_list.length + 1);
    expect(lines[1].startsWith(`1,${risk.call_list.find((c) => c.rank === 1)!.customer_id},`)).toBe(true);
  });

  test('the share-HIGH chart marks the runs where the version label changes', async ({ page }) => {
    await open(page, '#/calls');
    const chart = page.getByTestId('trend-chart');
    const f = trendFacts(trend)!;
    for (const s of f.switches) await expect(chart).toContainText(s.version);
    await expect(chart.locator('svg')).toHaveAttribute('aria-label', /the version label changes on/);
    await expect(page.getByText(/^Model per run:/)).toBeVisible();
  });
});

test.describe('live mode, empty and failing bodies', () => {
  test('both pages render from the live API', async ({ page }) => {
    const errors = watchErrors(page);
    const { calls } = await mockLive(page);
    await page.goto('./#/training');
    await expect(page.getByTestId('mode-chip')).toContainText('LIVE');
    await expect(page.getByTestId('training-section')).toHaveCount(5);
    await page.goto('./#/calls');
    await expect(page.getByTestId('call-table').locator(CALL_ROWS)).toHaveCount(8);
    for (const route of ['/api/training', '/api/eda', '/api/model', '/api/risk', '/api/trend']) expect(calls).toContain(`GET ${route}`);
    expect(errors).toEqual([]);
  });

  test('no training run and no scoring run: each page says what to do', async ({ page }) => {
    await mockLive(page, { '/api/training': (route) => json(route, null), '/api/risk': (route) => json(route, null) });
    await page.goto('./#/training');
    await expect(page.getByText('No completed training run yet. Start one from Pipeline run.')).toBeVisible();
    await page.goto('./#/calls');
    await expect(page.getByText('No scoring run yet. Start one from Pipeline run.')).toBeVisible();
  });

  test('a failing body names the broken part, and Retry loads the page', async ({ page }) => {
    let down = true;
    const failing = (body: string) => (route: Parameters<typeof json>[0]) =>
      (down ? json(route, { detail: 'database: DatabaseUnavailable' }, 503) : json(route, data(body)));
    await mockLive(page, { '/api/eda': failing('eda.json'), '/api/trend': failing('trend.json') });
    for (const [hash, ready] of [['#/training', 'training-section'], ['#/calls', 'calls-kpis']] as const) {
      down = true;
      await page.goto(`./${hash}`);
      await expect(page.getByRole('alert')).toContainText('database: DatabaseUnavailable');
      down = false;
      await page.getByTestId('retry').click();
      await expect(page.getByTestId(ready).first()).toBeVisible();
    }
  });
});
