// same math as train/model.py. slow, used for tests and when there's no webgpu

import type { Features } from './features.ts'
import type { Weights } from './weights.ts'

function rmsnorm(x: Float32Array, T: number, D: number, w: Float32Array, eps: number, out: Float32Array) {
  for (let t = 0; t < T; t++) {
    let ss = 0
    for (let d = 0; d < D; d++) ss += x[t * D + d]! ** 2
    const r = 1 / Math.sqrt(ss / D + eps)
    for (let d = 0; d < D; d++) out[t * D + d] = x[t * D + d]! * r * w[d]!
  }
}

export function forwardCPU(W: Weights, f: Features): Float32Array {
  const { dim: D, labels: L, dilations, global_at, eps } = W.config
  const T = f.count
  const x = new Float32Array(T * D)
  const ea = W.get('emb_a.weight')
  const eb = W.get('emb_b.weight')
  const es = W.get('emb_s.weight')
  for (let t = 0; t < T; t++) {
    const a = f.hashA[t]! * D
    const b = f.hashB[t]! * D
    const s = f.shape[t]! * D
    for (let d = 0; d < D; d++) x[t * D + d] = ea[a + d]! + eb[b + d]! + es[s + d]!
  }

  const h = new Float32Array(T * D)
  const c = new Float32Array(D)
  for (let i = 0; i < dilations.length; i++) {
    const dl = dilations[i]!
    const p = `blocks.${i}.`
    rmsnorm(x, T, D, W.get(p + 'norm.weight'), eps, h)
    const cw = W.get(p + 'conv.weight') // [out, in, 3]
    const cb = W.get(p + 'conv.bias')
    const pw = W.get(p + 'proj.weight') // [out, in]
    const pb = W.get(p + 'proj.bias')
    for (let t = 0; t < T; t++) {
      for (let o = 0; o < D; o++) {
        let acc = cb[o]!
        for (let k = 0; k < 3; k++) {
          const tt = t + (k - 1) * dl
          if (tt < 0 || tt >= T) continue
          for (let j = 0; j < D; j++) acc += cw[(o * D + j) * 3 + k]! * h[tt * D + j]!
        }
        c[o] = acc > 0 ? acc : 0
      }
      for (let o = 0; o < D; o++) {
        let acc = pb[o]!
        for (let j = 0; j < D; j++) acc += pw[o * D + j]! * c[j]!
        x[t * D + o]! += acc
      }
    }
    if (i === global_at) {
      const mean = new Float32Array(D)
      for (let t = 0; t < T; t++) for (let d = 0; d < D; d++) mean[d]! += x[t * D + d]!
      for (let d = 0; d < D; d++) mean[d]! /= Math.max(1, T)
      const gw = W.get('glob.weight')
      const gb = W.get('glob.bias')
      const g = new Float32Array(D)
      for (let o = 0; o < D; o++) {
        let acc = gb[o]!
        for (let j = 0; j < D; j++) acc += gw[o * D + j]! * mean[j]!
        g[o] = acc
      }
      for (let t = 0; t < T; t++) for (let d = 0; d < D; d++) x[t * D + d]! += g[d]!
    }
  }

  rmsnorm(x, T, D, W.get('norm.weight'), eps, h)
  const hw = W.get('head.weight')
  const hb = W.get('head.bias')
  const logits = new Float32Array(T * L)
  for (let t = 0; t < T; t++)
    for (let o = 0; o < L; o++) {
      let acc = hb[o]!
      for (let j = 0; j < D; j++) acc += hw[o * D + j]! * h[t * D + j]!
      logits[t * L + o] = acc
    }
  return logits
}

export function argmax(logits: Float32Array, L: number): Uint8Array {
  const T = logits.length / L
  const out = new Uint8Array(T)
  for (let t = 0; t < T; t++) {
    let best = 0
    for (let l = 1; l < L; l++) if (logits[t * L + l]! > logits[t * L + best]!) best = l
    out[t] = best
  }
  return out
}
