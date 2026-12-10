// shiki labels every char, our tokens take the label of their first char.
// no shiki import here so the demo can pass in a slimmed down highlighter.

import type { HighlighterCore } from 'shiki/core'
import { tokenize, Kind, type Tokens } from '../src/tokenizer.ts'
import { IGNORE } from '../src/labels.ts'
import { classifyScopes } from './scopes.ts'

export interface Labeled {
  tokens: Tokens
  labels: Uint8Array
  split: number // tokens straddling two labels
}

export function labelChars(h: Pick<HighlighterCore, 'codeToTokens'>, code: string, lang: string, theme: string): Uint8Array {
  const chars = new Uint8Array(code.length).fill(IGNORE)
  const lines = h.codeToTokens(code, {
    lang,
    theme,
    includeExplanation: 'scopeName',
    tokenizeMaxLineLength: 4000,
    tokenizeTimeLimit: 2000,
  }).tokens
  for (const line of lines) {
    for (const tok of line) {
      let off = tok.offset
      if (!tok.explanation) continue
      for (const ex of tok.explanation) {
        const label = classifyScopes(ex.scopes.map((s) => s.scopeName))
        chars.fill(label, off, off + ex.content.length)
        off += ex.content.length
      }
    }
  }
  return chars
}

export function labelWith(h: Pick<HighlighterCore, 'codeToTokens'>, code: string, lang: string, theme: string): Labeled {
  const chars = labelChars(h, code, lang, theme)
  const tokens = tokenize(code)
  const labels = new Uint8Array(tokens.count)
  let split = 0
  for (let i = 0; i < tokens.count; i++) {
    if (tokens.kind[i] === Kind.Newline) {
      labels[i] = IGNORE
      continue
    }
    const s = tokens.start[i]!
    const e = tokens.end[i]!
    const l = chars[s]!
    labels[i] = l
    for (let j = s + 1; j < e; j++) {
      if (chars[j] !== l) {
        split++
        break
      }
    }
  }
  return { tokens, labels, split }
}
