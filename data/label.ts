import { createHighlighter, type Highlighter } from 'shiki'
import type { HighlighterCore } from 'shiki/core'
import { labelWith, type Labeled } from './align.ts'

export type { Labeled } from './align.ts'

let hl: Highlighter | null = null
const loaded = new Set<string>()

export async function getHighlighter(langs: string[]): Promise<Highlighter> {
  if (!hl) hl = await createHighlighter({ themes: ['min-light'], langs: [] })
  for (const l of langs) {
    if (loaded.has(l)) continue
    await hl.loadLanguage(l as never)
    loaded.add(l)
  }
  return hl
}

export async function labelFile(code: string, lang: string): Promise<Labeled> {
  // the bundled highlighter's lang/theme types are narrower than core's, same object at runtime
  return labelWith((await getHighlighter([lang])) as unknown as HighlighterCore, code, lang, 'min-light')
}
