import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { create, globals } from 'webgpu'
import { parseWeights } from '../src/weights.ts'
import { forwardCPU, argmax } from '../src/cpu.ts'
import { createGPURunner, requestDevice } from '../src/gpu.ts'
import { tokenize } from '../src/tokenizer.ts'
import { featurize, type Features } from '../src/features.ts'

Object.assign(globalThis, globals)
const W = parseWeights(readFileSync(new URL('../weights/model.bin', import.meta.url)))
const fx = JSON.parse(readFileSync(new URL('./fixtures/parity.json', import.meta.url), 'utf8'))
const L = W.config.labels

// dawn segfaults if the instance gets gc'd while the device is alive, keep it around
const instance = create([])
let device: GPUDevice | null = null
try {
  device = await requestDevice(instance)
} catch {}
const skip = device ? false : 'no webgpu adapter'

const maxErr = (a: Float32Array, b: ArrayLike<number>) => {
  let e = 0
  for (let i = 0; i < a.length; i++) e = Math.max(e, Math.abs(a[i]! - b[i]!))
  return e
}
const slice = (f: Features, lo: number, hi: number): Features => ({
  count: hi - lo, hashA: f.hashA.subarray(lo, hi), hashB: f.hashB.subarray(lo, hi), shape: f.shape.subarray(lo, hi),
})

test('gpu matches torch fixtures', { skip }, async () => {
  const gpu = createGPURunner(device!, W)
  for (const c of fx.cases) {
    const f = { count: c.hashA.length, hashA: Uint32Array.from(c.hashA), hashB: Uint32Array.from(c.hashB), shape: Uint32Array.from(c.shape) }
    const r = await gpu.run(f, { logits: true })
    assert.ok(maxErr(r.logits!, c.logits) < 1e-2, c.lang)
    assert.deepEqual(Array.from(r.labels), Array.from(argmax(Float32Array.from(c.logits), L)))
  }
  gpu.destroy()
})

test('gpu matches cpu on a real file', { skip }, async () => {
  const src = readFileSync(new URL('../src/gpu.ts', import.meta.url), 'utf8')
  const f = featurize(src, tokenize(src), W.config.hash_buckets)
  const gpu = createGPURunner(device!, W)
  const r = await gpu.run(f, { logits: true })
  const cpu = forwardCPU(W, f)
  assert.ok(maxErr(r.logits!, cpu) < 1e-3, `max err ${maxErr(r.logits!, cpu)}`)
  assert.deepEqual(Array.from(r.labels), Array.from(argmax(cpu, L)))
  gpu.destroy()
})

test('windowed runs stitch correctly', { skip }, async () => {
  const src = readFileSync(new URL('../src/gpu.ts', import.meta.url), 'utf8')
  const f = featurize(src, tokenize(src), W.config.hash_buckets)
  const maxT = 1024
  const halo = W.config.dilations.reduce((a, b) => a + b, 0)
  assert.ok(f.count > maxT * 2)
  const gpu = createGPURunner(device!, W, { maxTokens: maxT })
  const r = await gpu.run(f)
  // same windows on the cpu
  const want = new Uint8Array(f.count)
  const step = maxT - 2 * halo
  for (let s = 0; s < f.count; s += step) {
    const lo = Math.max(0, s - halo)
    const hi = Math.min(f.count, s + step + halo)
    const l = argmax(forwardCPU(W, slice(f, lo, hi)), L)
    want.set(l.subarray(s - lo, s - lo + Math.min(step, f.count - s)), s)
  }
  assert.deepEqual(Array.from(r.labels), Array.from(want))
  gpu.destroy()
})

test('runs queue instead of racing', { skip }, async () => {
  const gpu = createGPURunner(device!, W)
  const a = 'const a = "x" // y\n'
  const b = '<div class="z">hi</div>\n'
  const fa = featurize(a, tokenize(a), W.config.hash_buckets)
  const fb = featurize(b, tokenize(b), W.config.hash_buckets)
  const [ra, rb] = await Promise.all([gpu.run(fa), gpu.run(fb)])
  assert.deepEqual(Array.from(ra.labels), Array.from(argmax(forwardCPU(W, fa), L)))
  assert.deepEqual(Array.from(rb.labels), Array.from(argmax(forwardCPU(W, fb), L)))
  gpu.destroy()
})

process.on('exit', () => void instance)
