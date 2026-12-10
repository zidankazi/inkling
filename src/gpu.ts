// webgpu version of cpu.ts. each conv block is one fused kernel with one
// thread per token: it reads its 3 neighbours once, does norm, conv, relu,
// proj and the residual in registers, and writes to the other ping-pong buffer.

import type { Features } from './features.ts'
import type { Weights } from './weights.ts'

const WG = 64
const PARAM_STRIDE = 256 // minUniformBufferOffsetAlignment

const shader = (D: number, L: number, eps: number) => /* wgsl */ `
const D: u32 = ${D}u;
const D4: u32 = ${D / 4}u;
const L: u32 = ${L}u;
const EPS: f32 = ${eps};

// weight offsets are in floats and always multiples of 4
struct P { T: u32, dil: u32, w0: u32, w1: u32, w2: u32, w3: u32, w4: u32, _pad: u32 }

@group(0) @binding(0) var<storage, read> W: array<f32>;
@group(0) @binding(1) var<storage, read> ids: array<u32>; // hashA, hashB, shape per token
@group(0) @binding(2) var<storage, read> xin: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> xout: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> logits: array<f32>;
@group(0) @binding(5) var<storage, read_write> m: array<vec4f, D4>; // file mean
@group(0) @binding(6) var<storage, read_write> labels: array<u32>;
@group(0) @binding(7) var<uniform> p: P;
@group(0) @binding(8) var<storage, read> W4: array<vec4f>; // same buffer as W

fn flat(g: vec3u, n: vec3u) -> u32 { return g.x + g.y * n.x * ${WG}u; }

// per (token, 4 channels)
@compute @workgroup_size(${WG})
fn embed(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) n: vec3u) {
  let i = flat(g, n);
  if (i >= p.T * D4) { return; }
  let t = i / D4;
  let d = i % D4;
  xout[i] = W4[(p.w0 + ids[t * 3u] * D) / 4u + d] + W4[(p.w1 + ids[t * 3u + 1u] * D) / 4u + d] + W4[(p.w2 + ids[t * 3u + 2u] * D) / 4u + d];
}

// w0 norm, w1 conv [k, out, in], w2 conv bias, w3 proj [out, in], w4 proj bias
@compute @workgroup_size(${WG})
fn block(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) n: vec3u) {
  let t = flat(g, n);
  if (t >= p.T) { return; }
  var acc: array<vec4f, D4>;
  for (var o = 0u; o < D4; o++) { acc[o] = W4[p.w2 / 4u + o]; }
  for (var k = 0u; k < 3u; k++) {
    let tt = i32(t) + (i32(k) - 1) * i32(p.dil);
    if (tt < 0 || tt >= i32(p.T)) { continue; }
    var v: array<vec4f, D4>;
    var ss = 0.0;
    for (var j = 0u; j < D4; j++) { v[j] = xin[u32(tt) * D4 + j]; ss += dot(v[j], v[j]); }
    let r = inverseSqrt(ss / f32(D) + EPS);
    for (var j = 0u; j < D4; j++) { v[j] *= r * W4[p.w0 / 4u + j]; }
    let wk = (p.w1 + k * D * D) / 4u;
    for (var o = 0u; o < D4; o++) {
      var s = vec4f();
      for (var j = 0u; j < D4; j++) {
        let row = wk + o * 4u * D4 + j;
        s += vec4f(dot(W4[row], v[j]), dot(W4[row + D4], v[j]), dot(W4[row + 2u * D4], v[j]), dot(W4[row + 3u * D4], v[j]));
      }
      acc[o] += s;
    }
  }
  for (var j = 0u; j < D4; j++) { acc[j] = max(acc[j], vec4f()); }
  let pw = p.w3 / 4u;
  for (var o = 0u; o < D4; o++) {
    var s = W4[p.w4 / 4u + o];
    for (var j = 0u; j < D4; j++) {
      let row = pw + o * 4u * D4 + j;
      s += vec4f(dot(W4[row], acc[j]), dot(W4[row + D4], acc[j]), dot(W4[row + 2u * D4], acc[j]), dot(W4[row + 3u * D4], acc[j]));
    }
    xout[t * D4 + o] = xin[t * D4 + o] + s;
  }
}

// one workgroup per 4 channels
var<workgroup> part: array<vec4f, 256>;
@compute @workgroup_size(256)
fn mean(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u) {
  let d = wg.x;
  var acc = vec4f();
  for (var t = l.x; t < p.T; t += 256u) { acc += xin[t * D4 + d]; }
  part[l.x] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (l.x < s) { part[l.x] += part[l.x + s]; }
    workgroupBarrier();
  }
  if (l.x == 0u) { m[d] = part[0] / f32(max(p.T, 1u)); }
}

// x + G m + b, per (token, 4 channels). w0 weight, w1 bias
@compute @workgroup_size(${WG})
fn glob(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) n: vec3u) {
  let i = flat(g, n);
  if (i >= p.T * D4) { return; }
  let o = i % D4;
  var s = W4[p.w1 / 4u + o];
  for (var j = 0u; j < D4; j++) {
    let row = p.w0 / 4u + o * 4u * D4 + j;
    s += vec4f(dot(W4[row], m[j]), dot(W4[row + D4], m[j]), dot(W4[row + 2u * D4], m[j]), dot(W4[row + 3u * D4], m[j]));
  }
  xout[i] = xin[i] + s;
}

// w0 final norm, w1 head [L, D], w2 head bias
@compute @workgroup_size(${WG})
fn head(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) n: vec3u) {
  let t = flat(g, n);
  if (t >= p.T) { return; }
  var v: array<vec4f, D4>;
  var ss = 0.0;
  for (var d = 0u; d < D4; d++) { v[d] = xin[t * D4 + d]; ss += dot(v[d], v[d]); }
  let r = inverseSqrt(ss / f32(D) + EPS);
  for (var d = 0u; d < D4; d++) { v[d] *= r * W4[p.w0 / 4u + d]; }
  var best = 0u;
  var bestV = -1e30;
  for (var o = 0u; o < L; o++) {
    var acc = W[p.w2 + o];
    for (var d = 0u; d < D4; d++) { acc += dot(W4[(p.w1 + o * D) / 4u + d], v[d]); }
    logits[t * L + o] = acc;
    if (acc > bestV) { bestV = acc; best = o; }
  }
  labels[t] = best;
}
`

type Kernel = 'embed' | 'block' | 'mean' | 'glob' | 'head'
interface Step {
  kernel: Kernel
  perToken: boolean // otherwise per (token, 4 channels)
  params: number[] // dil, w0..w4
}

export interface GPURunner {
  run(f: Features, opts?: { logits?: boolean }): Promise<{ labels: Uint32Array; logits?: Float32Array }>
  destroy(): void
}

export async function requestDevice(gpu: GPU = navigator.gpu): Promise<GPUDevice> {
  const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' })
  if (!adapter) throw new Error('no webgpu adapter')
  return adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
    },
  })
}

// torch conv weight is [out, in, k]; the shader wants [k, out, in] so the inner loop is contiguous
function convKOI(w: Float32Array, D: number): Float32Array {
  const out = new Float32Array(w.length)
  for (let o = 0; o < D; o++) for (let i = 0; i < D; i++) for (let k = 0; k < 3; k++) out[(k * D + o) * D + i] = w[(o * D + i) * 3 + k]!
  return out
}

export function createGPURunner(device: GPUDevice, W: Weights, opts: { maxTokens?: number } = {}): GPURunner {
  const { dim: D, labels: L, dilations, global_at, eps } = W.config
  if (D % 4) throw new Error('model dim must be a multiple of 4')
  const limit = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize)
  const maxT = Math.min(opts.maxTokens ?? Infinity, Math.floor(limit / (D * 4)))
  const halo = dilations.reduce((a, b) => a + b, 0) // how far a token can see
  if (maxT <= 2 * halo) throw new Error(`gpu buffers too small (${maxT} tokens)`)

  // pack every tensor into one f32 buffer
  const tensors = new Map<string, Float32Array>()
  for (const n of ['emb_a.weight', 'emb_b.weight', 'emb_s.weight', 'glob.weight', 'glob.bias', 'norm.weight', 'head.weight', 'head.bias']) tensors.set(n, W.get(n))
  dilations.forEach((_, i) => {
    for (const n of ['norm.weight', 'conv.bias', 'proj.weight', 'proj.bias']) tensors.set(`blocks.${i}.${n}`, W.get(`blocks.${i}.${n}`))
    tensors.set(`blocks.${i}.conv.weight`, convKOI(W.get(`blocks.${i}.conv.weight`), D))
  })
  const off: Record<string, number> = {}
  let total = 0
  for (const [n, t] of tensors) {
    off[n] = total
    total += Math.ceil(t.length / 4) * 4 // keep every tensor vec4 aligned
  }
  const packed = new Float32Array(total)
  for (const [n, t] of tensors) packed.set(t, off[n])
  const wBuf = device.createBuffer({ size: packed.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
  device.queue.writeBuffer(wBuf, 0, packed)

  const steps: Step[] = [{ kernel: 'embed', perToken: false, params: [0, off['emb_a.weight']!, off['emb_b.weight']!, off['emb_s.weight']!] }]
  dilations.forEach((dil, i) => {
    const b = (n: string) => off[`blocks.${i}.${n}`]!
    steps.push({ kernel: 'block', perToken: true, params: [dil, b('norm.weight'), b('conv.weight'), b('conv.bias'), b('proj.weight'), b('proj.bias')] })
    if (i === global_at) {
      steps.push({ kernel: 'mean', perToken: true, params: [0] })
      steps.push({ kernel: 'glob', perToken: false, params: [0, off['glob.weight']!, off['glob.bias']!] })
    }
  })
  steps.push({ kernel: 'head', perToken: true, params: [0, off['norm.weight']!, off['head.weight']!, off['head.bias']!] })

  const module = device.createShaderModule({ code: shader(D, L, eps) })
  const buffer = (b: GPUBufferBindingLayout): GPUBindGroupLayoutEntry => ({ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: b })
  const ro = buffer({ type: 'read-only-storage' })
  const rw = buffer({ type: 'storage' })
  const entries = [ro, ro, ro, rw, rw, rw, rw, buffer({ type: 'uniform', hasDynamicOffset: true, minBindingSize: 32 }), ro]
  const layout = device.createBindGroupLayout({ entries: entries.map((e, binding) => ({ ...e, binding })) })
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] })
  const pipelines = Object.fromEntries(
    (['embed', 'block', 'mean', 'glob', 'head'] as Kernel[]).map((k) => [
      k,
      device.createComputePipeline({ layout: pipelineLayout, compute: { module, entryPoint: k } }),
    ]),
  ) as Record<Kernel, GPUComputePipeline>

  const paramBuf = device.createBuffer({ size: steps.length * PARAM_STRIDE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
  const maxGroups = device.limits.maxComputeWorkgroupsPerDimension

  // activation buffers, regrown as needed. a and b ping-pong between steps
  let cap = 0
  let bufs: { ids: GPUBuffer; a: GPUBuffer; b: GPUBuffer; logits: GPUBuffer; m: GPUBuffer; labels: GPUBuffer; read: GPUBuffer; readLogits: GPUBuffer } | null =
    null
  let groups: [GPUBindGroup, GPUBindGroup] | null = null // [a -> b, b -> a]
  const ensure = (T: number) => {
    if (T <= cap && bufs) return
    cap = Math.min(maxT, Math.max(T, cap * 2, 1024))
    if (bufs) for (const b of Object.values(bufs)) b.destroy()
    const mk = (size: number, usage: number) => device.createBuffer({ size, usage })
    const S = GPUBufferUsage.STORAGE
    const B = bufs = {
      ids: mk(cap * 12, S | GPUBufferUsage.COPY_DST),
      a: mk(cap * D * 4, S),
      b: mk(cap * D * 4, S),
      logits: mk(cap * L * 4, S | GPUBufferUsage.COPY_SRC),
      m: mk(D * 4, S),
      labels: mk(cap * 4, S | GPUBufferUsage.COPY_SRC),
      read: mk(cap * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST),
      readLogits: mk(cap * L * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST),
    }
    const group = (from: GPUBuffer, to: GPUBuffer) => {
      const entries: GPUBindGroupEntry[] = [wBuf, B.ids, from, to, B.logits, B.m, B.labels].map((buffer, binding) => ({ binding, resource: { buffer } }))
      entries.push({ binding: 7, resource: { buffer: paramBuf, size: 32 } }, { binding: 8, resource: { buffer: wBuf } })
      return device.createBindGroup({ layout, entries })
    }
    groups = [group(B.a, B.b), group(B.b, B.a)]
  }

  // one run at a time: they share buffers
  let queue: Promise<unknown> = Promise.resolve()

  // some browsers sit on a finished map until more gpu work shows up, so
  // keep submitting nothing until it lands
  const nudged = async (map: Promise<void>) => {
    const t = setInterval(() => device.queue.submit([]), 50)
    try {
      await map
    } finally {
      clearInterval(t)
    }
  }

  const runOnce = async (f: Features, wantLogits: boolean) => {
    const T = f.count
    if (T === 0) return { labels: new Uint32Array(0), logits: wantLogits ? new Float32Array(0) : undefined }
    ensure(T)
    const b = bufs!

    const ids = new Uint32Array(T * 3)
    for (let t = 0; t < T; t++) {
      ids[t * 3] = f.hashA[t]!
      ids[t * 3 + 1] = f.hashB[t]!
      ids[t * 3 + 2] = f.shape[t]!
    }
    device.queue.writeBuffer(b.ids, 0, ids)

    const params = new Uint32Array((steps.length * PARAM_STRIDE) / 4)
    steps.forEach((s, i) => {
      params[(i * PARAM_STRIDE) / 4] = T
      params.set(s.params, (i * PARAM_STRIDE) / 4 + 1)
    })
    device.queue.writeBuffer(paramBuf, 0, params)

    const enc = device.createCommandEncoder()
    const pass = enc.beginComputePass()
    let cur = 1 // embed writes into a, i.e. the b -> a group
    steps.forEach((s, i) => {
      pass.setPipeline(pipelines[s.kernel])
      pass.setBindGroup(0, groups![cur]!, [i * PARAM_STRIDE])
      if (s.kernel === 'mean') {
        pass.dispatchWorkgroups(D / 4)
        return
      }
      const n = Math.ceil((s.perToken ? T : (T * D) / 4) / WG)
      const gx = Math.min(n, maxGroups)
      pass.dispatchWorkgroups(gx, Math.ceil(n / gx))
      if (s.kernel !== 'head') cur ^= 1 // whatever we wrote is the next step's input
    })
    pass.end()
    enc.copyBufferToBuffer(b.labels, 0, b.read, 0, T * 4)
    if (wantLogits) enc.copyBufferToBuffer(b.logits, 0, b.readLogits, 0, T * L * 4)
    device.queue.submit([enc.finish()])

    await nudged(b.read.mapAsync(GPUMapMode.READ, 0, T * 4))
    const labels = new Uint32Array(b.read.getMappedRange(0, T * 4).slice(0))
    b.read.unmap()
    let logits: Float32Array | undefined
    if (wantLogits) {
      await nudged(b.readLogits.mapAsync(GPUMapMode.READ, 0, T * L * 4))
      logits = new Float32Array(b.readLogits.getMappedRange(0, T * L * 4).slice(0))
      b.readLogits.unmap()
    }
    return { labels, logits }
  }

  // files too big for one pass go through in windows that overlap by `halo`
  // tokens, so every kept token still sees its full neighbourhood. only the
  // file mean is per window instead of per file.
  const runAll = async (f: Features, wantLogits: boolean) => {
    const T = f.count
    if (T <= maxT) return runOnce(f, wantLogits)
    const labels = new Uint32Array(T)
    const logits = wantLogits ? new Float32Array(T * L) : undefined
    const step = maxT - 2 * halo
    for (let s = 0; s < T; s += step) {
      const lo = Math.max(0, s - halo)
      const hi = Math.min(T, s + step + halo)
      const sub = { count: hi - lo, hashA: f.hashA.subarray(lo, hi), hashB: f.hashB.subarray(lo, hi), shape: f.shape.subarray(lo, hi) }
      const r = await runOnce(sub, wantLogits)
      const n = Math.min(step, T - s)
      labels.set(r.labels.subarray(s - lo, s - lo + n), s)
      if (logits) logits.set(r.logits!.subarray((s - lo) * L, (s - lo + n) * L), s * L)
    }
    return { labels, logits }
  }

  return {
    run(f, opts) {
      const r = queue.then(() => runAll(f, !!opts?.logits))
      queue = r.catch(() => {})
      return r
    },
    destroy() {
      if (bufs) for (const b of Object.values(bufs)) b.destroy()
      wBuf.destroy()
      paramBuf.destroy()
    },
  }
}
