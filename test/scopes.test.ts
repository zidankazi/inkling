import { test } from 'node:test'
import assert from 'node:assert/strict'
import { classifyScopes } from '../data/scopes.ts'
import { labelFile } from '../data/label.ts'
import { LABELS, IGNORE } from '../src/labels.ts'

const c = (s: string) => LABELS[classifyScopes(s.split(' '))]

test('containers win over leaves', () => {
  assert.equal(c('source.ts comment.line.double-slash.ts punctuation.definition.comment.ts'), 'comment')
  assert.equal(c('source.ts string.quoted.double.ts constant.character.escape.ts'), 'string')
})

test('embedding boundaries return to code', () => {
  assert.equal(c('source.ts string.template.ts meta.template.expression.ts variable.other.readwrite.ts'), 'plain')
  assert.equal(c('text.html.basic comment.block.html source.js keyword.control.js'), 'keyword')
})

test('leaf rules', () => {
  assert.equal(c('source.ts constant.numeric.decimal.ts'), 'number')
  assert.equal(c('source.ts keyword.operator.arithmetic.ts'), 'operator')
  assert.equal(c('source.ts keyword.operator.expression.typeof.ts'), 'keyword')
  assert.equal(c('source.c storage.type.built-in.primitive.c'), 'type')
  assert.equal(c('source.ts storage.type.ts'), 'keyword')
  assert.equal(c('source.ts meta.function-call.ts entity.name.function.ts'), 'function')
  assert.equal(c('text.html.basic meta.tag entity.name.tag.html'), 'tag')
  assert.equal(c('text.html.basic meta.tag entity.other.attribute-name.html'), 'property')
  assert.equal(c('source.ts variable.other.readwrite.ts'), 'plain')
})

test('labelFile aligns Shiki labels to our tokens', async () => {
  const code = 'let n = 1 // c\n'
  const { tokens, labels } = await labelFile(code, 'javascript')
  const got = Array.from(labels, (l, i) => [code.slice(tokens.start[i], tokens.end[i]), l === IGNORE ? '-' : LABELS[l]])
  assert.deepEqual(got, [
    ['let', 'keyword'], ['n', 'plain'], ['=', 'operator'], ['1', 'number'],
    ['/', 'comment'], ['/', 'comment'], ['c', 'comment'], ['\n', '-'],
  ])
})
