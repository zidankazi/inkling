// words, numbers, single symbols and newlines. whitespace is a flag on the
// next token, not a token itself. any change here means retraining.

export const Kind = { Word: 0, Number: 1, Symbol: 2, Newline: 3 } as const
export type Kind = (typeof Kind)[keyof typeof Kind]

export const FLAG_SPACE_BEFORE = 1
export const FLAG_LINE_START = 2

export interface Tokens {
  count: number
  start: Uint32Array
  end: Uint32Array
  kind: Uint8Array
  flags: Uint8Array
}

const C = { Word: 0, Digit: 1, Space: 2, Newline: 3, Symbol: 4, Dollar: 5 } as const
type C = (typeof C)[keyof typeof C]

const ASCII = new Uint8Array(128)
for (let i = 0; i < 128; i++) {
  const ch = String.fromCharCode(i)
  if (ch === '\n') ASCII[i] = C.Newline
  else if (ch === ' ' || ch === '\t' || ch === '\r' || ch === '\f' || ch === '\v') ASCII[i] = C.Space
  else if (ch >= '0' && ch <= '9') ASCII[i] = C.Digit
  else if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch === '_') ASCII[i] = C.Word
  else if (ch === '$') ASCII[i] = C.Dollar
  else if (i < 32 || i === 127) ASCII[i] = C.Space
  else ASCII[i] = C.Symbol
}

function cls(code: number): C {
  if (code < 128) return ASCII[code] as C
  // non-ascii is a word char unless it's some kind of space
  if (code === 0xa0 || code === 0xfeff || code === 0x3000 || (code >= 0x2000 && code <= 0x200b) || code === 0x2028 || code === 0x2029)
    return C.Space
  return C.Word
}

const isWordish = (c: C) => c === C.Word || c === C.Digit

export function tokenize(src: string): Tokens {
  const n = src.length
  let cap = Math.max(16, Math.ceil(n / 2))
  let start = new Uint32Array(cap)
  let end = new Uint32Array(cap)
  let kind = new Uint8Array(cap)
  let flags = new Uint8Array(cap)
  let count = 0

  const push = (s: number, e: number, k: Kind, f: number) => {
    if (count === cap) {
      cap *= 2
      const grow = <T extends Uint32Array | Uint8Array>(a: T, C: new (n: number) => T) => {
        const b = new C(cap)
        b.set(a)
        return b
      }
      start = grow(start, Uint32Array)
      end = grow(end, Uint32Array)
      kind = grow(kind, Uint8Array)
      flags = grow(flags, Uint8Array)
    }
    start[count] = s
    end[count] = e
    kind[count] = k
    flags[count] = f
    count++
  }

  let i = 0
  let space = false
  let lineStart = true
  while (i < n) {
    const c = cls(src.charCodeAt(i))
    if (c === C.Space) {
      space = true
      i++
      continue
    }
    const f = (space ? FLAG_SPACE_BEFORE : 0) | (lineStart ? FLAG_LINE_START : 0)
    space = false
    lineStart = false

    if (c === C.Newline) {
      push(i, i + 1, Kind.Newline, f)
      lineStart = true
      i++
    } else if (c === C.Word || c === C.Dollar) {
      // $ only starts a word ($el, $var), so `a${` still splits
      const s = i++
      while (i < n && isWordish(cls(src.charCodeAt(i)))) i++
      push(s, i, Kind.Word, f)
    } else if (c === C.Digit) {
      const s = i++
      for (;;) {
        while (i < n && isWordish(cls(src.charCodeAt(i)))) i++
        const ch = src.charCodeAt(i)
        const prev = src.charCodeAt(i - 1)
        const next = src.charCodeAt(i + 1)
        const nextIsDigit = next >= 48 && next <= 57
        // 1.5  /  1e-5  /  1E+10
        if (ch === 46 /* . */ && nextIsDigit) i++
        else if ((ch === 43 || ch === 45) /* + - */ && (prev === 101 || prev === 69) /* e E */ && nextIsDigit) i++
        else break
      }
      push(s, i, Kind.Number, f)
    } else {
      push(i, i + 1, Kind.Symbol, f)
      i++
    }
  }

  return {
    count,
    start: start.subarray(0, count),
    end: end.subarray(0, count),
    kind: kind.subarray(0, count),
    flags: flags.subarray(0, count),
  }
}
