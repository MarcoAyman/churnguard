import { describe, expect, it } from 'vitest';
import { MISSING, fmtDate, fmtDec, fmtEur, fmtInt, fmtMoney, fmtMonthDay, fmtP, fmtPct, fmtProb, fmtSigned, fmtTs, shortSha } from './format';

describe('format', () => {
  it('prints integers with thousands separators and a dash when missing', () => {
    expect(fmtInt(5630)).toBe('5,630');
    expect(fmtInt(null)).toBe(MISSING);
  });
  it('prints decimals, probabilities and shares', () => {
    expect(fmtDec(0.38017091, 4)).toBe('0.3802');
    expect(fmtProb(0.911126)).toBe('0.911');
    expect(fmtPct(0.0822368)).toBe('8.2%');
    expect(fmtPct(0.0822368, 2)).toBe('8.22%');
  });
  it('prints euros', () => {
    expect(fmtEur(6551.97)).toBe('6,552 EUR');
    expect(fmtMoney(136.67)).toBe('136.67');
  });
  it('prints p-values like the stage files: scientific below 0.001, else two significant digits', () => {
    expect(fmtP(7.2e-34)).toBe('7.2e-34');
    expect(fmtP(0.0014)).toBe('0.0014');
    expect(fmtP(0.71)).toBe('0.71');
    expect(fmtP(null)).toBe(MISSING);
  });
  it('prints signed effect sizes', () => {
    expect(fmtSigned(-1.031, 2)).toBe('-1.03');
    expect(fmtSigned(0.28, 2)).toBe('+0.28');
  });
  it('prints timestamps in UTC to the minute', () => {
    expect(fmtTs('2026-12-18T17:26:37.123+01:00')).toBe('2026-12-18 16:26 UTC');
    expect(fmtDate('2026-12-18T17:26:37+00:00')).toBe('2026-12-18');
    expect(fmtMonthDay('2027-01-19')).toBe('01-19');
    expect(fmtTs(null)).toBe(MISSING);
  });
  it('shortens hashes', () => {
    expect(shortSha('0db9bf02aa11223344556677889900aabbccddeeff00112233445566778891da')).toBe('0db9bf02...91da');
  });
});
