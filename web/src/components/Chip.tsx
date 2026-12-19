import { toneOf, type Tone } from '../model/status';
import css from './Chip.module.css';

/** A status word in a bordered chip: colour never carries the meaning alone (spec 3.1). */
export function Chip({ word, tone, live = false }: { word: string; tone?: Tone; live?: boolean }) {
  const t = tone ?? toneOf(word);
  return (
    <span className={`${css.chip} ${css[t]}`}>
      <span className={live ? `${css.mark} cg-live` : css.mark} aria-hidden="true" />
      {word.toUpperCase()}
    </span>
  );
}
