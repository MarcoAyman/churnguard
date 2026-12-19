import { expect, test } from '@playwright/test';
import type { OverviewBody } from '../src/api/types';
import { overviewCopy } from '../src/copy/overview';
import { fmtDec, fmtInt } from '../src/model/format';
import { caught } from '../src/model/overview';
import { data, open } from './support';

const body = data<OverviewBody>('overview.json');

test('the overview shows the snapshot numbers', async ({ page }) => {
  await open(page, '#/');
  const s = body.latest_scoring!;
  const latest = page.getByTestId('overview-latest');
  await expect(latest).toContainText(s.as_of_date);
  await expect(latest).toContainText(fmtInt(s.scored));
  await expect(latest).toContainText(`${fmtInt(s.call_list)} customers on the call list`);
  const t = body.results!.model.test!;
  const leak = page.getByTestId('overview-leak');
  await expect(leak).toContainText(fmtDec(t.auc_roc, 3));
  await expect(leak).toContainText(`${fmtInt(body.results!.dataset!.copies_removed)} copies removed`);
  await expect(page.getByTestId('overview-stages').locator('li')).toHaveCount(3 + body.stages.length);
});

test('the months are named simulated, and the footnote gives the numbers on the customers it actually scores', async ({ page }) => {
  await open(page, '#/');
  await expect(page.getByTestId('overview-latest')).toContainText(`as of ${body.latest_scoring!.as_of_date} (simulated month)`);
  const ts = body.results!.model.test_scoreable!;
  const k = caught(ts);
  await expect(page.getByTestId('overview-leak')).toContainText(
    `On the customers it actually scores (tenure-0 customers get an onboarding call instead): AUC ${fmtDec(ts.auc_roc, 3)}, recall ${fmtDec(ts.recall, 3)} (${fmtInt(k.caught)} of ${fmtInt(ts.n_churned)} churners), precision ${fmtDec(ts.precision, 3)} (${fmtInt(k.right)} of ${fmtInt(ts.flagged)} flags), ${fmtInt(ts.n_samples)} customers.`);
  await expect(page.locator('main')).not.toContainText('real outcomes');
});

test('a stage card that warned says why, in its manifest\'s words; the stack chips share the footer row', async ({ page }) => {
  await open(page, '#/');
  const warned = body.stages.filter((s) => s.state !== 'OK' && s.warnings?.length);
  expect(warned.length).toBeGreaterThan(0);
  const shown = page.getByTestId('stage-warning');
  await expect(shown).toHaveCount(warned.length);
  for (const [i, s] of warned.entries()) await expect(shown.nth(i)).toHaveText(s.warnings![0]);
  const footer = page.locator('footer');
  for (const chip of overviewCopy.stack) await expect(footer).toContainText(chip);
});

test('Run project leads to the run page', async ({ page }) => {
  await open(page, '#/');
  await page.getByRole('link', { name: 'Run project' }).click();
  await expect(page).toHaveURL(/#\/run$/);
});
