// model inputs per token: two hashes of the text (no vocab, two tables so
// collisions mostly cancel out) and a shape id (kind/case/length/spacing).

import { FLAG_LINE_START, FLAG_SPACE_BEFORE, Kind, type Tokens } from './tokenizer.ts'

export const FEATURE_VERSION = 1
export const HASH_BUCKETS = 2048

const CASE_CLASSES = 5
const LEN_CLASSES = 5
export const SHAPE_COUNT = 4 * CASE_CLASSES * LEN_CLASSES * 2 * 2 // 400

export interface Features {
  count: number
  hashA: Uint32Array
  hashB: Uint32Array
  shape: Uint32Array
}

// 0 lower | 1 Capitalized | 2 ALL_CAPS | 3 camelCase | 4 other
function caseClass(src: string, s: number, e: number): number {
  let upper = 0
  let lower = 0
  for (let i = s; i < e; i++) {
    const c = src.charCodeAt(i)
    if (c >= 65 && c <= 90) upper++
    else if (c >= 97 && c <= 122) lower++
  }
  const first = src.charCodeAt(s)
  const firstUpper = first >= 65 && first <= 90
  const firstLower = first >= 97 && first <= 122
  if (upper === 0 && firstLower) return 0
  if (firstUpper && lower > 0) return 1
  if (upper >= 2 && lower === 0) return 2
  if (firstLower && upper > 0) return 3
  return 4
}

function lenClass(len: number): number {
  if (len <= 1) return 0
  if (len === 2) return 1
  if (len <= 4) return 2
  if (len <= 8) return 3
  return 4
}

// fnv-1a, then murmur3 fmix
function fnv(src: string, s: number, e: number): number {
  let h = 0x811c9dc5
  for (let i = s; i < e; i++) {
    h ^= src.charCodeAt(i)
    h = Math.imul(h, 0x01000193)
  }
  return h >>> 0
}

function fmix(h: number): number {
  h ^= h >>> 16
  h = Math.imul(h, 0x85ebca6b)
  h ^= h >>> 13
  h = Math.imul(h, 0xc2b2ae35)
  h ^= h >>> 16
  return h >>> 0
}

// smaller models use fewer rows. any power of two up to HASH_BUCKETS works, and
// because (x % 2048) % 1024 === x % 1024 the dataset never needs rebuilding
export function featurize(src: string, t: Tokens, buckets = HASH_BUCKETS): Features {
  if (buckets > HASH_BUCKETS || buckets & (buckets - 1)) throw new Error(`bad bucket count ${buckets}`)
  const n = t.count
  const hashA = new Uint32Array(n)
  const hashB = new Uint32Array(n)
  const shape = new Uint32Array(n)
  for (let i = 0; i < n; i++) {
    const s = t.start[i]!
    const e = t.end[i]!
    const k = t.kind[i]!
    const f = t.flags[i]!
    const h = fnv(src, s, e)
    hashA[i] = fmix(h) % buckets
    hashB[i] = fmix(h ^ 0x9e3779b9) % buckets
    const cc = k === Kind.Word ? caseClass(src, s, e) : 0
    const lc = lenClass(e - s)
    const sp = f & FLAG_SPACE_BEFORE ? 1 : 0
    const ls = f & FLAG_LINE_START ? 1 : 0
    shape[i] = (((k * CASE_CLASSES + cc) * LEN_CLASSES + lc) * 2 + sp) * 2 + ls
  }
  return { count: n, hashA, hashB, shape }
}
