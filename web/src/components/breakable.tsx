import type { ReactNode } from 'react';

/** Text with a soft break point (<wbr>) after each separator. Paths break only after `/` by default, so a file
 * name stays whole whenever it fits on its line (panes and drawer alike); CSS `overflow-wrap: anywhere` stays the
 * last resort. */
export function breakable(text: string, after: RegExp = /(?<=\/)/): ReactNode[] {
  return text.split(after).flatMap((part, i) => (i ? [<wbr key={i} />, part] : [part]));
}
