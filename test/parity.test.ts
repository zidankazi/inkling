import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { parseWeights } from '../src/weights.ts'
import { forwardCPU, argmax } from '../src/cpu.ts'

const W = parseWeights(readFileSync(new URL('../weights/model.bin', import.meta.url)))
const fx = JSON.parse(readFileSync(new URL('./fixtures/parity.json', import.meta.url), 'utf8'))

for (const c of fx.cases) {
  test(`cpu forward matches torch (${c.lang})`, () => {
    const n = c.hashA.length
    const logits = forwardCPU(W, { count: n, hashA: Uint32Array.from(c.hashA), hashB: Uint32Array.from(c.hashB), shape: Uint32Array.from(c.shape) })
    let maxErr = 0
    for (let i = 0; i < logits.length; i++) maxErr = Math.max(maxErr, Math.abs(logits[i]! - c.logits[i]))
    assert.ok(maxErr < 1e-2, `max abs error ${maxErr}`)
    assert.deepEqual(argmax(logits, fx.labels), argmax(Float32Array.from(c.logits), fx.labels))
  })
}
