import { tokenize, Kind, type Tokens } from './tokenizer.ts'
import { featurize } from './features.ts'
import { parseWeights, type Weights } from './weights.ts'
import { forwardCPU, argmax } from './cpu.ts'
import { createGPURunner, requestDevice, type GPURunner } from './gpu.ts'
import { toSpans, type Span } from './spans.ts'

export { LABELS, type Label } from './labels.ts'
export type { Span } from './spans.ts'

export interface Options {
  /** model.bin contents or where to fetch it from. defaults to the bundled model */
  weights?: ArrayBuffer | Uint8Array | string | URL
  /** use this device instead of requesting one */
  device?: GPUDevice
  /** a GPU to request a device from (node: `create([])` from the webgpu package). null forces cpu */
  gpu?: GPU | null
}

export interface Inkling {
  parse(code: string): Promise<Span[]>
  /** per-token labels, before merging into spans */
  tokens(code: string): Promise<{ tokens: Tokens; labels: Uint32Array | Uint8Array }>
  readonly backend: 'webgpu' | 'cpu'
  destroy(): void
}

async function loadWeights(src: Options['weights']): Promise<Weights> {
  if (src instanceof ArrayBuffer || src instanceof Uint8Array) return parseWeights(src)
  const url = src ? new URL(src, import.meta.url) : new URL('../weights/model.bin', import.meta.url)
  if (url.protocol === 'file:') {
    const fs = 'node:fs/promises' // hidden from bundlers, only reached in node
    const { readFile } = await import(/* @vite-ignore */ fs)
    return parseWeights(await readFile(url))
  }
  const res = await fetch(url)
  if (!res.ok) throw new Error(`couldn't load weights from ${url}: ${res.status}`)
  return parseWeights(await res.arrayBuffer())
}

export async function createInkling(opts: Options = {}): Promise<Inkling> {
  const W = await loadWeights(opts.weights)

  let runner: GPURunner | null = null
  const gpu = opts.gpu === undefined ? globalThis.navigator?.gpu : opts.gpu
  if (opts.device) runner = createGPURunner(opts.device, W)
  else if (gpu) {
    try {
      runner = createGPURunner(await requestDevice(gpu), W)
    } catch {
      // no adapter, fall back to cpu
    }
  }

  const label = async (code: string) => {
    const tokens = tokenize(code)
    const f = featurize(code, tokens, W.config.hash_buckets)
    const labels = runner ? (await runner.run(f)).labels : argmax(forwardCPU(W, f), W.config.labels)
    for (let i = 0; i < tokens.count; i++) if (tokens.kind[i] === Kind.Newline) labels[i] = 0
    return { tokens, labels }
  }

  return {
    backend: runner ? 'webgpu' : 'cpu',
    tokens: label,
    async parse(code) {
      const { tokens, labels } = await label(code)
      return toSpans(tokens, labels)
    },
    destroy() {
      runner?.destroy()
      // dawn's node bindings free the instance if `gpu` is collected while its
      // device is still busy, and crash. mentioning it here keeps it alive for
      // as long as this object is
      void gpu
    },
  }
}

let shared: Promise<Inkling> | null = null

/** parse with a shared default instance */
export async function parse(code: string): Promise<Span[]> {
  shared ??= createInkling()
  return (await shared).parse(code)
}
