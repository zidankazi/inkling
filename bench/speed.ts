// node bench/speed.ts [chars]
// times every highlighter on the same blob of held-out typescript and javascript.
// needs corpus/ (pnpm corpus). writes bench/results.json -> speed

import { createReadStream, readFileSync, writeFileSync, existsSync } from 'node:fs'
import { createInterface } from 'node:readline'
import { cpus } from 'node:os'
import { create, globals } from 'webgpu'
import { createInkling } from '../src/index.ts'
import { tokenize } from '../src/tokenizer.ts'
import { featurize } from '../src/features.ts'
import { createHighlighter } from 'shiki'
import { highlightHljs, highlightPrism } from './others.ts'

Object.assign(globalThis, globals)
const instance = create([])
const target = Number(process.argv[2] ?? 5_000_000)

let code = ''
for await (const line of createInterface({ input: createReadStream('corpus/files.jsonl') })) {
  const f = JSON.parse(line)
  if (f.split === 'test' && (f.lang === 'typescript' || f.lang === 'javascript')) code += f.text + '\n'
  if (code.length >= target) break
}
while (code.length < target) code += code
code = code.slice(0, target)

const time = async (runs: number, fn: () => unknown) => {
  await fn() // warm up
  const ts: number[] = []
  for (let i = 0; i < runs; i++) {
    const t0 = performance.now()
    await fn()
    ts.push(performance.now() - t0)
  }
  return Math.round(ts.sort((a, b) => a - b)[runs >> 1]!)
}
const fmt = (ms: number) => (ms < 1000 ? `${ms}ms` : `${(ms / 1000).toFixed(2)}s`)

console.log(`${(code.length / 1e6).toFixed(2)}M chars, ${(tokenize(code).count / 1e6).toFixed(2)}M tokens\n`)
const ms: Record<string, number> = {}

const gpu = await createInkling({ gpu: instance })
ms['tokenize'] = await time(5, () => featurize(code, tokenize(code)))
ms['inkling'] = await time(5, () => gpu.parse(code))
gpu.destroy()

ms['prism'] = await time(3, () => highlightPrism(code, 'typescript'))
ms['highlight.js'] = await time(3, () => highlightHljs(code, 'typescript'))

const hl = await createHighlighter({ themes: ['github-dark'], langs: ['typescript'] })
ms['shiki'] = await time(1, () => hl.codeToTokens(code, { lang: 'typescript', theme: 'github-dark' }))

// the cpu fallback is too slow for 5M, so time a slice and scale up
const slice = code.slice(0, 200_000)
const cpu = await createInkling({ gpu: null })
ms['inkling (cpu)'] = Math.round(((await time(1, () => cpu.parse(slice))) * code.length) / slice.length)

for (const [k, v] of Object.entries(ms)) console.log(k.padEnd(16), fmt(v))

const results = existsSync('bench/results.json') ? JSON.parse(readFileSync('bench/results.json', 'utf8')) : {}
results.speed = {
  date: new Date().toISOString().slice(0, 10),
  chars: code.length,
  machine: cpus()[0]?.model ?? 'unknown',
  method: 'median warmed run, node + dawn for webgpu; inkling (cpu) extrapolated from 200k chars',
  ms,
}
writeFileSync('bench/results.json', JSON.stringify(results, null, 2) + '\n')
void instance
