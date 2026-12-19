import { describe, expect, it } from 'vitest';
import { MISSING, fmtDate, fmtDec, fmtEur, fmtInt, fmtMoney, fmtMonthDay, fmtP, fmtPct, fmtProb, fmtSigned, fmtTs, previewCell, previewNumber, shortSha } from './format';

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

  it('prints preview numbers with at most four decimals, never a non-zero value as 0', () => {
    expect(previewNumber(0.0018792132988132)).toBe('0.0019');
    expect(previewNumber(2.870503597122302)).toBe('2.8705');
    expect(previewNumber(0.5)).toBe('0.5');
    expect(previewNumber(8.0)).toBe('8');
    expect(previewNumber(4198.0)).toBe('4198');
    expect(previewNumber(-0.12345)).toBe('-0.1235');
    expect(previewNumber(3.2e-9)).toBe('3.2e-9');
    expect(previewNumber(0)).toBe('0');
  });
  it('preview cells keep the exact value for the title and split JSON objects into whole pairs', () => {
    expect(previewCell(0.0018792132988132)).toEqual({ text: '0.0019', exact: '0.0018792132988132', pairs: null });
    expect(previewCell(663)).toEqual({ text: '663', exact: null, pairs: null });
    expect(previewCell(null)).toEqual({ text: MISSING, exact: null, pairs: null });
    expect(previewCell(true)).toEqual({ text: 'true', exact: null, pairs: null });
    expect(previewCell('HIGH')).toEqual({ text: 'HIGH', exact: null, pairs: null });
    const json = '{"Credit Card": 0.30752, "UPI": 0.075196, "__other__": 0.0}';
    expect(previewCell(json)).toEqual({ text: json, exact: json, pairs: ['"Credit Card": 0.3075', '"UPI": 0.0752', '"__other__": 0'] });
    expect(previewCell('{not json').pairs).toBeNull();
    expect(previewCell('[1, 2]').pairs).toBeNull();
  });
});
