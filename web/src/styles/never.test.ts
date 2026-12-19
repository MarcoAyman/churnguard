/** Spec sections 3.1, 3.4 and 14, checked in every non-test source file under src/. */
import { readFileSync, readdirSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { PALETTE, TABLE_COLOURS } from './tokens';

const SRC = new URL('../', import.meta.url);
const strip = (text: string): string => text.replace(/\/\*[\s\S]*?\*\//g, '').replace(/(^|[^:'"])\/\/.*$/gm, '$1');
const files = (readdirSync(SRC, { recursive: true }) as string[])
  .filter((f) => /\.(ts|tsx|css)$/.test(f) && !f.endsWith('.test.ts'))
  .map((f) => ({ path: f.replaceAll('\\', '/'), code: strip(readFileSync(new URL(f, SRC), 'utf-8')) }));
const ALLOWED = new Set([...Object.values(PALETTE), ...Object.values(TABLE_COLOURS)].map((h) => h.toLowerCase()));
const GRADIENT_FILES = ['components/StageRail.module.css', 'views/Overview.module.css'];
const KEYFRAMES = new Set(['cg-pulse', 'cg-rise', 'cg-grow', 'cg-line']);

describe('the never list', () => {
  it('uses no colour outside the palette', () => {
    const bad = files.flatMap(({ path, code }) => [
      ...[...code.matchAll(/#[0-9a-fA-F]{8}\b|#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b/g)]
        .map((m) => m[0].toLowerCase())
        .filter((hex) => !ALLOWED.has(hex))
        .map((hex) => `${path}: ${hex}`),
      ...[...code.matchAll(/\b(?:rgba?|hsla?)\(/g)].map((m) => `${path}: ${m[0]}`),
    ]);
    expect(bad).toEqual([]);
  });
  it('draws gradients only in the hero and the rail', () => {
    const bad = files.filter(({ path, code }) => /-gradient\(/.test(code) && !GRADIENT_FILES.includes(path));
    expect(bad.map((f) => f.path)).toEqual([]);
  });
  it('has no glass, glow, 3D or motion library', () => {
    const banned = [/backdrop-filter/i, /text-shadow/i, /['"]three(?:\/[\w./-]*)?['"]/, /framer-motion/, /@react-three/, /perspective\(/, /rotate3d|rotateX|rotateY/];
    const bad = files.flatMap(({ path, code }) => banned.filter((re) => re.test(code)).map((re) => `${path}: ${re}`));
    expect(bad).toEqual([]);
  });
  it('declares only the four spec keyframes', () => {
    const names = files.flatMap(({ code }) => [...code.matchAll(/@keyframes\s+([\w-]+)/g)].map((m) => m[1]));
    expect(names.filter((n) => !KEYFRAMES.has(n))).toEqual([]);
  });
  it('sets font families only through the tokens', () => {
    const bad = files.filter(({ path, code }) => path !== 'styles/tokens.css' && /font-family:(?!\s*var\(--font-)/.test(code));
    expect(bad.map((f) => f.path)).toEqual([]);
  });
});
