// node bench/size.ts
// what each highlighter costs to ship: one minified browser bundle per library
// (plus inkling's weights), brotli compressed. writes bench/results.json -> size

import { build } from 'esbuild'
import { brotliCompressSync, constants } from 'node:zlib'
import { readFileSync, writeFileSync, existsSync } from 'node:fs'
import { parseWeights } from '../src/weights.ts'

const SIX = ['typescript', 'javascript', 'python', 'rust', 'go', 'css']

const entries: Record<string, string> = {
  inkling: `export { createInkling } from './src/index.ts'`,
  'highlight.js': [
    `import hljs from 'highlight.js/lib/core'`,
    ...SIX.map((l) => `import ${l} from 'highlight.js/lib/languages/${l}'; hljs.registerLanguage('${l}', ${l})`),
    `export default hljs`,
  ].join('\n'),
  prism: [
    `import Prism from 'prismjs'`, // core ships with javascript, css and markup
    ...['typescript', 'python', 'rust', 'go'].map((l) => `import 'prismjs/components/prism-${l}.js'`),
    `export default Prism`,
  ].join('\n'),
  shiki: [
    `import { createHighlighterCore } from 'shiki/core'`,
    `import { createOnigurumaEngine } from 'shiki/engine/oniguruma'`,
    `export default () => createHighlighterCore({`,
    `  themes: [import('shiki/themes/github-light.mjs')],`,
    `  langs: [${SIX.map((l) => `import('shiki/langs/${l}.mjs')`).join(', ')}],`,
    `  engine: createOnigurumaEngine(import('shiki/wasm')),`,
    `})`,
  ].join('\n'),
}

const brotli = (b: Uint8Array) => brotliCompressSync(b, { params: { [constants.BROTLI_PARAM_QUALITY]: 11 } }).length

const bytes: Record<string, number> = {}
for (const [name, contents] of Object.entries(entries)) {
  const r = await build({
    stdin: { contents, resolveDir: process.cwd(), loader: 'ts' },
    bundle: true,
    minify: true,
    format: 'esm',
    platform: 'browser',
    target: 'es2022',
    write: false,
    splitting: false,
    external: ['node:*'],
    logLevel: 'error',
  })
  bytes[name] = r.outputFiles.reduce((a, f) => a + brotli(f.contents), 0)
}
bytes['inkling weights'] = brotli(readFileSync('weights/model.bin'))

for (const [k, v] of Object.entries(bytes)) console.log(k.padEnd(16), (v / 1024).toFixed(1), 'KB')

const results = existsSync('bench/results.json') ? JSON.parse(readFileSync('bench/results.json', 'utf8')) : {}
results.size = {
  date: new Date().toISOString().slice(0, 10),
  method: `minified browser bundle, brotli 11. libraries with ${SIX.join(', ')}; inkling with every language`,
  bytes,
  // the page's hashing example needs the table size the shipped model uses
  hash_buckets: parseWeights(readFileSync('weights/model.bin')).config.hash_buckets,
}
writeFileSync('bench/results.json', JSON.stringify(results, null, 2) + '\n')
