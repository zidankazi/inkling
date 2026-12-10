// loads weights/model.bin, see train/export.py for the layout

export interface ModelConfig {
  hash_buckets: number
  shape_count: number
  labels: number
  dim: number
  dilations: number[]
  global_at: number
  eps: number
}

export interface Weights {
  config: ModelConfig
  get(name: string): Float32Array
}

function f16ToF32(h: number): number {
  const s = h & 0x8000 ? -1 : 1
  const e = (h >> 10) & 0x1f
  const m = h & 0x3ff
  if (e === 0) return s * m * 2 ** -24
  if (e === 31) return m ? NaN : s * Infinity
  return s * (1 + m / 1024) * 2 ** (e - 15)
}

interface Entry {
  shape: number[]
  offset: number // format 1: in f16 elements. format 2: in bytes
  bits?: 16 | 8 | 4
  scale?: number // byte offset of the per-row f16 scales
}

export function parseWeights(buf: ArrayBuffer | Uint8Array): Weights {
  const bytes = buf instanceof Uint8Array ? buf : new Uint8Array(buf)
  const magic = String.fromCharCode(...bytes.subarray(0, 4))
  if (magic !== 'LXR1' && magic !== 'LXR2') throw new Error(`not a model file (magic ${JSON.stringify(magic)})`)
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const headerLen = view.getUint32(4, true)
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + headerLen)))
  if (header.format !== 1 && header.format !== 2) throw new Error('unsupported model format')
  const base = 8 + headerLen
  const table = new Map<string, Entry>()
  for (const t of header.tensors) table.set(t.name, t)
  const f16 = (byte: number) => f16ToF32(view.getUint16(base + byte, true))

  const decode = (t: Entry): Float32Array => {
    const n = t.shape.reduce((a, b) => a * b, 1)
    const out = new Float32Array(n)
    if (header.format === 1) {
      for (let i = 0; i < n; i++) out[i] = f16(2 * (t.offset + i))
      return out
    }
    if (t.bits === 16) {
      for (let i = 0; i < n; i++) out[i] = f16(t.offset + 2 * i)
      return out
    }
    // per-row quantized: value = q * scale[row]
    const rowLen = n / t.shape[0]!
    for (let i = 0; i < n; i++) {
      let q: number
      if (t.bits === 8) q = view.getInt8(base + t.offset + i)
      else {
        const byte = bytes[base + t.offset + (i >> 1)]!
        q = (i & 1 ? byte >> 4 : byte & 15) - 8
      }
      out[i] = q * f16(t.scale! + 2 * Math.floor(i / rowLen))
    }
    return out
  }

  const cache = new Map<string, Float32Array>()
  return {
    config: header.config,
    get(name) {
      const hit = cache.get(name)
      if (hit) return hit
      const t = table.get(name)
      if (!t) throw new Error(`missing tensor ${name}`)
      const out = decode(t)
      cache.set(name, out)
      return out
    },
  }
}
