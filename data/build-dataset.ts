// node data/build-dataset.ts [--limit N]
// writes build/dataset/{train,test,unseen}/: hash_a.u16 hash_b.u16 shape.u16 label.u8 files.json

import { createReadStream, mkdirSync, writeFileSync, openSync, writeSync, closeSync } from 'node:fs'
import { createInterface } from 'node:readline'
import { Worker } from 'node:worker_threads'
import { availableParallelism } from 'node:os'
import { UNSEEN_LANGS, type Split } from './repos.ts'
import { FEATURE_VERSION, HASH_BUCKETS, SHAPE_COUNT } from '../src/features.ts'
import { LABELS, IGNORE } from '../src/labels.ts'

// without a cap markdown ends up as a fifth of the data
const TRAIN_CHARS_PER_LANG = 2_000_000
const OUT = 'build/dataset'

const limitArg = process.argv.indexOf('--limit')
const LIMIT = limitArg > 0 ? Number(process.argv[limitArg + 1]) : Infinity

interface Entry { repo: string; split: Split; path: string; lang: string; text: string }
type OutSplit = 'train' | 'test' | 'unseen'

const entries: Entry[] = []
const rl = createInterface({ input: createReadStream('corpus/files.jsonl') })
for await (const line of rl) {
  entries.push(JSON.parse(line))
  if (entries.length >= LIMIT) break
}

const charsPerLang = new Map<string, number>()
const jobs: { e: Entry; split: OutSplit }[] = []
for (const e of entries) {
  let split: OutSplit = e.split
  if (UNSEEN_LANGS.has(e.lang)) split = 'unseen'
  else if (split === 'train') {
    const c = charsPerLang.get(e.lang) ?? 0
    if (c >= TRAIN_CHARS_PER_LANG) continue
    charsPerLang.set(e.lang, c + e.text.length)
  }
  jobs.push({ e, split })
}

class Writer {
  fds: Record<string, number>
  files: { repo: string; path: string; lang: string; offset: number; count: number }[] = []
  tokens = 0
  hist = new Array(LABELS.length).fill(0)
  split: OutSplit
  constructor(split: OutSplit) {
    this.split = split
    const dir = `${OUT}/${split}`
    mkdirSync(dir, { recursive: true })
    this.fds = Object.fromEntries(['hash_a.u16', 'hash_b.u16', 'shape.u16', 'label.u8'].map((n) => [n, openSync(`${dir}/${n}`, 'w')]))
  }
  add(e: Entry, r: { hashA: Uint32Array; hashB: Uint32Array; shape: Uint32Array; labels: Uint8Array; count: number }) {
    writeSync(this.fds['hash_a.u16']!, Uint16Array.from(r.hashA))
    writeSync(this.fds['hash_b.u16']!, Uint16Array.from(r.hashB))
    writeSync(this.fds['shape.u16']!, Uint16Array.from(r.shape))
    writeSync(this.fds['label.u8']!, r.labels)
    this.files.push({ repo: e.repo, path: e.path, lang: e.lang, offset: this.tokens, count: r.count })
    this.tokens += r.count
    for (const l of r.labels) if (l !== IGNORE) this.hist[l]++
  }
  close() {
    for (const fd of Object.values(this.fds)) closeSync(fd)
    writeFileSync(`${OUT}/${this.split}/files.json`, JSON.stringify(this.files))
  }
}

const writers = { train: new Writer('train'), test: new Writer('test'), unseen: new Writer('unseen') }
const nWorkers = Math.max(1, availableParallelism() - 1)
console.log(`labeling ${jobs.length} files with ${nWorkers} workers`)

let next = 0
let done = 0
let failed = 0
let splitTokens = 0
const t0 = Date.now()
await Promise.all(
  Array.from({ length: nWorkers }, () => {
    const w = new Worker(new URL('./label-worker.ts', import.meta.url))
    return new Promise<void>((resolve) => {
      const pump = () => {
        if (next >= jobs.length) {
          w.terminate().then(() => resolve())
          return
        }
        const id = next++
        w.postMessage({ id, text: jobs[id]!.e.text, lang: jobs[id]!.e.lang })
      }
      w.on('message', (r) => {
        const job = jobs[r.id]!
        if (r.ok) {
          writers[job.split].add(job.e, r)
          splitTokens += r.split
        } else {
          failed++
          console.warn(`!! ${job.e.repo}/${job.e.path}: ${r.error}`)
        }
        if (++done % 500 === 0) console.log(`${done}/${jobs.length}  ${((Date.now() - t0) / 1000).toFixed(0)}s`)
        pump()
      })
      pump()
    })
  }),
)

for (const w of Object.values(writers)) w.close()
writeFileSync(
  `${OUT}/meta.json`,
  JSON.stringify({ featureVersion: FEATURE_VERSION, hashBuckets: HASH_BUCKETS, shapeCount: SHAPE_COUNT, labels: LABELS, ignore: IGNORE }, null, 2),
)

console.log(`\ndone in ${((Date.now() - t0) / 1000).toFixed(0)}s, ${failed} failed, ${splitTokens} tokens straddled two labels`)
for (const w of Object.values(writers)) {
  const total = w.hist.reduce((a, b) => a + b, 0)
  console.log(`${w.split.padEnd(7)} ${String(w.files.length).padStart(6)} files ${String(w.tokens).padStart(10)} tokens`)
  console.log('        ' + LABELS.map((l, i) => `${l} ${((100 * w.hist[i]) / total).toFixed(1)}%`).join('  '))
}
