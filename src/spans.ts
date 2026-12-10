import { LABELS, type Label } from './labels.ts'
import type { Tokens } from './tokenizer.ts'

export interface Span {
  type: Label
  start: number
  end: number
}

// plain tokens aren't emitted
export function toSpans(t: Tokens, labels: ArrayLike<number>): Span[] {
  const out: Span[] = []
  let cur: Span | null = null
  for (let i = 0; i < t.count; i++) {
    const l = labels[i]!
    if (l === 0) {
      cur = null
      continue
    }
    const type = LABELS[l]!
    if (cur && cur.type === type) cur.end = t.end[i]!
    else out.push((cur = { type, start: t.start[i]!, end: t.end[i]! }))
  }
  return out
}
