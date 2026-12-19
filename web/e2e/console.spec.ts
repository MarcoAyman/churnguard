import { expect, test } from '@playwright/test';
import { data, expectNoHorizontalScroll, open, shot } from './support';

const PAGES = [
  ['#/', 'overview'],
  ['#/run', 'run'],
  ['#/training', 'training'],
  ['#/calls', 'calls'],
  ['#/monitoring', 'monitoring'],
  ['#/db', 'database'],
] as const;

test.describe('shell', () => {
  for (const [hash, name] of PAGES) {
    test(`${name} renders in snapshot mode without errors or sideways scroll`, async ({ page }, info) => {
      const errors = await open(page, hash);
      await expect(page.getByTestId('stage-rail')).toBeVisible();
      await expectNoHorizontalScroll(page);
      await shot(page, info, name);
      expect(errors).toEqual([]);
    });
  }

  test('the chips name the snapshot and the production model', async ({ page }) => {
    const meta = data<{ snapshot_of: string; model_version: string }>('meta.json');
    await open(page, '#/');
    await expect(page.getByTestId('mode-chip')).toContainText(meta.snapshot_of.slice(0, 10));
    await expect(page.getByTestId('model-chip')).toHaveText(`${meta.model_version} production`);
  });

  test('tabs are links that mark the current page', async ({ page }) => {
    await open(page, '#/calls');
    await expect(page.getByRole('link', { name: 'Who to call' })).toHaveAttribute('aria-current', 'page');
    await page.getByRole('link', { name: 'Monitoring' }).click();
    await expect(page).toHaveURL(/#\/monitoring$/);
    await expect(page.getByRole('link', { name: 'Monitoring' })).toHaveAttribute('aria-current', 'page');
  });

  test('the skip link moves focus to the page without changing the route', async ({ page }) => {
    await open(page, '#/training');
    await page.keyboard.press('Tab');
    await expect(page.getByRole('link', { name: 'Skip to content' })).toBeFocused();
    await page.keyboard.press('Enter');
    await expect(page.locator('main')).toBeFocused();
    await expect(page).toHaveURL(/#\/training$/);
  });
});
