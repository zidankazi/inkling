// shiki with only the grammars the samples need
import { createHighlighterCore } from 'shiki/core'
import { createOnigurumaEngine } from 'shiki/engine/oniguruma'
import { labelWith } from '../data/align.ts'

const hl = createHighlighterCore({
  themes: [import('shiki/themes/min-light.mjs')],
  langs: [
    import('shiki/langs/typescript.mjs'),
    import('shiki/langs/python.mjs'),
    import('shiki/langs/rust.mjs'),
    import('shiki/langs/go.mjs'),
    import('shiki/langs/html.mjs'),
    import('shiki/langs/css.mjs'),
    import('shiki/langs/elixir.mjs'),
    import('shiki/langs/zig.mjs'),
    import('shiki/langs/dart.mjs'),
  ],
  engine: createOnigurumaEngine(import('shiki/wasm')),
})

export async function teacherLabels(code: string, lang: string) {
  return labelWith(await hl, code, lang, 'min-light').labels
}
