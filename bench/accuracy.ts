// node bench/accuracy.ts
// how often inkling, highlight.js and prism agree with shiki, token by token, on
// files from repos none of them were tuned on (inkling's held-out test split).
// writes bench/results.json -> accuracy

import { createReadStream, readFileSync, writeFileSync, existsSync } from 'node:fs'
import { createInterface } from 'node:readline'
import { create, globals } from 'webgpu'
import { createInkling } from '../src/index.ts'
import { IGNORE } from '../src/labels.ts'
import { labelFile } from '../data/label.ts'
import { UNSEEN_LANGS } from '../data/repos.ts'
import { LANGS, hljsChars, prismChars } from './others.ts'

Object.assign(globalThis, globals)
const instance = create([])
const ink = await createInkling({ gpu: instance })

const FILES_PER_LANG = 40
const CHARS_PER_LANG = 200_000
const MIN_TOKENS = 1000 // below this a language is noise, not a score

const byLang = new Map<string, string[]>()
const chars = new Map<string, number>()
for await (const line of createInterface({ input: createReadStream('corpus/files.jsonl') })) {
  const f = JSON.parse(line)
  if (f.split !== 'test' || !LANGS[f.lang]) continue
  const list = byLang.get(f.lang) ?? []
  if (list.length >= FILES_PER_LANG || (chars.get(f.lang) ?? 0) >= CHARS_PER_LANG) continue
  list.push(f.text)
  byLang.set(f.lang, list)
  chars.set(f.lang, (chars.get(f.lang) ?? 0) + f.text.length)
}

const ENGINES = ['inkling', 'prism', 'highlight.js'] as const
type Engine = (typeof ENGINES)[number]
const perLang: Record<string, { tokens: number; files: number; has: Record<Engine, boolean>; agree: Record<Engine, number> }> = {}

for (const [lang, files] of byLang) {
  const [hl, pr] = LANGS[lang]!
  const has = { inkling: true, prism: pr !== null, 'highlight.js': hl !== null }
  const r = (perLang[lang] = { tokens: 0, files: 0, has, agree: { inkling: 0, prism: 0, 'highlight.js': 0 } })
  for (const code of files) {
    let truth, mine, h, p
    try {
      truth = await labelFile(code, lang)
      mine = (await ink.tokens(code)).labels
      h = hl ? hljsChars(code, hl) : null
      p = pr ? prismChars(code, pr) : null
    } catch {
      continue // dropped for everyone, so all engines are scored on the same tokens
    }
    const t = truth.tokens
    r.files++
    for (let i = 0; i < t.count; i++) {
      const want = truth.labels[i]!
      if (want === IGNORE) continue
      const s = t.start[i]!
      r.tokens++
      if (mine[i] === want) r.agree.inkling++
      if (h && h[s] === want) r.agree['highlight.js']++
      if (p && p[s] === want) r.agree.prism++
    }
  }
  const pct = (e: Engine) => (r.has[e] ? ((100 * r.agree[e]) / r.tokens).toFixed(1) : 'n/a').padStart(5)
  console.log(`${lang.padEnd(12)} ${String(r.files).padStart(3)} files ${String(r.tokens).padStart(7)} tokens   inkling ${pct('inkling')}  prism ${pct('prism')}  hljs ${pct('highlight.js')}`)
}

for (const [l, r] of Object.entries(perLang)) if (r.tokens < MIN_TOKENS) delete perLang[l]

// only languages every library supports, so nobody's average skips a hard one
const summarize = (langs: string[]) => {
  const rows = langs.map((l) => perLang[l]!).filter((r) => ENGINES.every((e) => r.has[e]))
  // every language counts the same, so a few huge languages can't carry the average
  const macro = (e: Engine) => rows.reduce((a, r) => a + r.agree[e] / r.tokens, 0) / rows.length
  return Object.fromEntries(ENGINES.map((e) => [e, +(100 * macro(e)).toFixed(1)]))
}
const seen = Object.keys(perLang).filter((l) => !UNSEEN_LANGS.has(l))
const unseen = Object.keys(perLang).filter((l) => UNSEEN_LANGS.has(l))

const results = existsSync('bench/results.json') ? JSON.parse(readFileSync('bench/results.json', 'utf8')) : {}
results.accuracy = {
  date: new Date().toISOString().slice(0, 10),
  method: 'token agreement with shiki on held-out repos, mean over languages',
  seen: summarize(seen),
  unseen: summarize(unseen),
  languages: Object.fromEntries(
    Object.entries(perLang).map(([l, r]) => [
      l,
      {
        tokens: r.tokens,
        unseen: UNSEEN_LANGS.has(l),
        ...Object.fromEntries(ENGINES.map((e) => [e, r.has[e] ? +((100 * r.agree[e]) / r.tokens).toFixed(1) : null])),
      },
    ]),
  ),
}
writeFileSync('bench/results.json', JSON.stringify(results, null, 2) + '\n')
console.log('\nseen languages  ', results.accuracy.seen, '\nunseen languages', results.accuracy.unseen)
ink.destroy()
void instance
