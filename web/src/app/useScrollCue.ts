import { useEffect, useState, type RefObject } from 'react';

export interface ScrollCue { left: boolean; right: boolean; down: boolean }

/** Which edges of a scroll box still hide content: the box shows a fade there, so a phone reader sees that a
 * wide table goes on to the right or a capped one goes on below. Updated on scroll and on resize. */
export function useScrollCue(ref: RefObject<HTMLElement | null>): ScrollCue {
  const [cue, setCue] = useState<ScrollCue>({ left: false, right: false, down: false });
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const update = () => {
      const next = {
        left: el.scrollLeft > 1,
        right: el.scrollLeft + el.clientWidth < el.scrollWidth - 1,
        down: el.scrollTop + el.clientHeight < el.scrollHeight - 1,
      };
      setCue((prev) => (prev.left === next.left && prev.right === next.right && prev.down === next.down ? prev : next));
    };
    update();
    el.addEventListener('scroll', update, { passive: true });
    const observer = new ResizeObserver(update);
    observer.observe(el);
    if (el.firstElementChild) observer.observe(el.firstElementChild);
    return () => {
      el.removeEventListener('scroll', update);
      observer.disconnect();
    };
  }, [ref]);
  return cue;
}
