import { readFileSync } from 'node:fs';
import { expect, type Locator, type Page, type TestInfo } from '@playwright/test';

/** The committed snapshot: tests compare what the page shows with these files. */
export const data = <T>(rel: string): T => JSON.parse(readFileSync(new URL(`../public/data/${rel}`, import.meta.url), 'utf-8')) as T;

export function watchErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text());
  });
  page.on('pageerror', (e) => errors.push(e.message));
  return errors;
}

/** Opens a hash route of the static build and waits for the snapshot chip and the page title. */
export async function open(page: Page, hash: string): Promise<string[]> {
  const errors = watchErrors(page);
  await page.goto(`./${hash}`);
  await expect(page.getByTestId('mode-chip')).toContainText('SNAPSHOT');
  await expect(page.getByTestId('page-title')).toBeVisible();
  return errors;
}

/** Presses Tab until `target` holds the focus (the element must be reachable from the keyboard alone). */
export async function tabTo(page: Page, target: Locator, max = 80): Promise<void> {
  for (let i = 0; i < max; i += 1) {
    await page.keyboard.press('Tab');
    if (await target.evaluate((el) => el === document.activeElement)) return;
  }
  throw new Error('not reachable with Tab');
}

export async function expectNoHorizontalScroll(page: Page): Promise<void> {
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(overflow).toBeLessThanOrEqual(0);
}

// Finite CSS animations (the 550 ms page rise, bar growth) are fast-forwarded to their end state before each capture.
const PART = 6000; // a headless full-page capture wraps past about 8192 px: taller pages are shot in parts

export async function shot(page: Page, info: TestInfo, name: string): Promise<void> {
  // count-ups (Overview) run on requestAnimationFrame, not CSS: wait until every one shows its final value
  await expect(page.locator('[data-counting]')).toHaveCount(0);
  const path = (suffix: string) => `e2e/screenshots/${info.project.name}/${name}${suffix}.png`;
  const size = await page.evaluate(() => ({ w: document.documentElement.clientWidth, h: document.documentElement.scrollHeight }));
  if (size.h <= 8000) {
    await page.screenshot({ path: path(''), fullPage: true, animations: 'disabled' });
    return;
  }
  for (let y = 0, n = 1; y < size.h; y += PART, n += 1) {
    await page.screenshot({ path: path(`-${n}`), fullPage: true, animations: 'disabled', clip: { x: 0, y, width: size.w, height: Math.min(PART, size.h - y) } });
  }
}
