/** Spec 8.7: every block of the removed Streamlit dashboard has a home in the console. One test per Streamlit
 * block, on the static build; each names the console view and the elements that took the block over. */
import { expect, test, type Page } from '@playwright/test';
import { callsCopy } from '../src/copy/calls';
import { monitoringCopy } from '../src/copy/monitoring';
import { trainingCopy } from '../src/copy/training';
import { open } from './support';

const visible = async (page: Page, ...ids: string[]) => {
  for (const id of ids) await expect(page.getByTestId(id).first(), id).toBeVisible();
};

test.describe('Streamlit parity', () => {
  test('status caption: run heartbeat header on Monitoring, production model in the top bar', async ({ page }) => {
    await open(page, '#/monitoring');
    await visible(page, 'heartbeat', 'model-chip');
  });

  test('sales tab: KPIs, who to call first, new customers, trend and the CSV on Who to call', async ({ page }) => {
    await open(page, '#/calls');
    await visible(page, 'calls-kpis', 'call-table', 'trend-chart', 'call-csv');
    await expect(page.getByText(callsCopy.onboarding, { exact: true })).toBeVisible();
  });

  test('last training: threshold, SHAP, MLflow id, metric sets and gates in Training sections 4 and 5; registry on Monitoring', async ({ page }) => {
    await open(page, '#/training');
    const s4 = page.locator('[data-testid="training-section"][data-n="4"]');
    await expect(s4.getByTestId('threshold-curve')).toBeVisible();
    await expect(s4.getByTestId('shap-bars')).toBeVisible();
    await expect(s4).toContainText('MLflow run');
    const s5 = page.locator('[data-testid="training-section"][data-n="5"]');
    await expect(s5.getByRole('region', { name: trainingCopy.setsCaption })).toBeVisible();
    await expect(s5.getByText('PASS', { exact: true }).first()).toBeVisible();
    await open(page, '#/monitoring');
    await visible(page, 'registry');
  });

  test('ML engineer tab: heartbeat, data drift, schema and prediction drift, delayed labels, registry, quarantine on Monitoring', async ({ page }) => {
    await open(page, '#/monitoring');
    await visible(page, 'heartbeat', 'psi-bars', 'psi-history', 'schema-table', 'cohort-table', 'registry', 'quarantine');
    await expect(page.getByText(monitoringCopy.prediction.eyebrow, { exact: true })).toBeVisible();
  });

  test('lineage: the prediction-id lookup on Database', async ({ page }) => {
    await open(page, '#/db/predictions');
    await visible(page, 'lineage-input');
  });

  test('EDA tab: feature decisions, the encoding rule chart and churn by tenure segment in Training sections 2 and 3', async ({ page }) => {
    await open(page, '#/training');
    const s2 = page.locator('[data-testid="training-section"][data-n="2"]');
    await expect(s2.getByRole('region', { name: trainingCopy.categoricalCaption })).toBeVisible();
    await expect(s2.getByText(trainingCopy.tenure, { exact: true })).toBeVisible();
    await expect(s2).toContainText('Dashed line: the target-encoding rule');
    await expect(page.locator('[data-testid="training-section"][data-n="3"]')).toBeVisible();
  });

  test('database tab: ten table cards, the columns and rows of the selected object on Database', async ({ page }) => {
    await open(page, '#/db');
    await expect(page.getByTestId('db-table-card')).toHaveCount(10);
    await visible(page, 'db-columns', 'db-rows', 'db-view-card');
  });

  test('pipeline run page: nine stage panes and the stage drawer on Pipeline run', async ({ page }) => {
    await open(page, '#/run');
    await expect(page.locator('[data-testid="pane"]').first()).toBeVisible();
    expect(await page.getByTestId('pane').count()).toBeGreaterThanOrEqual(9);
    await visible(page, 'drawer', 'run-controls');
  });
});
