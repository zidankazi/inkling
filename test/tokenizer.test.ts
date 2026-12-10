import { test } from 'node:test'
import assert from 'node:assert/strict'
import { tokenize, Kind, FLAG_SPACE_BEFORE, FLAG_LINE_START } from '../src/tokenizer.ts'
import { featurize, HASH_BUCKETS, SHAPE_COUNT } from '../src/features.ts'
import { toSpans } from '../src/spans.ts'

const texts = (src: string) => {
  const t = tokenize(src)
  return Array.from({ length: t.count }, (_, i) => src.slice(t.start[i], t.end[i]))
}

test('splits words, numbers, symbols, newlines', () => {
  assert.deepEqual(texts('const x = 42;\n'), ['const', 'x', '=', '42', ';', '\n'])
  assert.deepEqual(texts('a+=b'), ['a', '+', '=', 'b'])
  assert.deepEqual(texts('$el _priv café'), ['$el', '_priv', 'café'])
  assert.deepEqual(texts('`a${b}`'), ['`', 'a', '$', '{', 'b', '}', '`'])
})

test('numbers keep decimals, exponents and suffixes', () => {
  assert.deepEqual(texts('1.5 1e-5 2E+10 0xff 10px 3u8 1..2'), ['1.5', '1e-5', '2E+10', '0xff', '10px', '3u8', '1', '.', '.', '2'])
  assert.deepEqual(texts('a-1'), ['a', '-', '1'])
})

test('flags record spacing and line starts', () => {
  const t = tokenize('  if (x)\n\ty')
  const k = Array.from(t.kind)
  assert.deepEqual(k, [Kind.Word, Kind.Symbol, Kind.Word, Kind.Symbol, Kind.Newline, Kind.Word])
  assert.equal(t.flags[0], FLAG_SPACE_BEFORE | FLAG_LINE_START) // if
  assert.equal(t.flags[1], FLAG_SPACE_BEFORE) // (
  assert.equal(t.flags[2], 0) // x
  assert.equal(t.flags[5], FLAG_SPACE_BEFORE | FLAG_LINE_START) // y
})

test('handles CRLF, unicode spaces and empty input', () => {
  assert.deepEqual(texts('a\r\nb'), ['a', '\n', 'b'])
  assert.deepEqual(texts('a b'), ['a', 'b'])
  assert.equal(tokenize('').count, 0)
})

test('grows past the initial capacity', () => {
  const src = ';'.repeat(10_000)
  assert.equal(tokenize(src).count, 10_000)
})

test('features are deterministic and in range', () => {
  const src = 'function fooBar(MAX_N, Thing) { return 1 }'
  const a = featurize(src, tokenize(src))
  const b = featurize(src, tokenize(src))
  assert.deepEqual(a, b)
  for (let i = 0; i < a.count; i++) {
    assert.ok(a.hashA[i]! < HASH_BUCKETS && a.hashB[i]! < HASH_BUCKETS)
    assert.ok(a.shape[i]! < SHAPE_COUNT)
  }
  // Same text -> same hash, regardless of position.
  const s2 = 'x x'
  const f2 = featurize(s2, tokenize(s2))
  assert.equal(f2.hashA[0], f2.hashA[1])
  assert.notEqual(f2.shape[0], f2.shape[1]) // second x has a space before it
})

test('spans merge adjacent labels and skip plain', () => {
  const src = '// hi there\nx'
  const t = tokenize(src) // / / hi there \n x
  const spans = toSpans(t, [1, 1, 1, 1, 0, 0])
  assert.deepEqual(spans, [{ type: 'comment', start: 0, end: 11 }])
})
