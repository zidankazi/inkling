import { test } from 'node:test'
import assert from 'node:assert/strict'
import { create, globals } from 'webgpu'
import { createInkling } from '../src/index.ts'

Object.assign(globalThis, globals)
const instance = create([])

const code = `// add two numbers
function add(a, b) {
  return a + b + 42
}
const s = "hello"
`

const show = (spans: { type: string; start: number; end: number }[]) => spans.map((s) => `${s.type}:${code.slice(s.start, s.end)}`)

test('cpu and webgpu give the same spans', async () => {
  const cpu = await createInkling({ gpu: null })
  const gpu = await createInkling({ gpu: instance })
  assert.equal(cpu.backend, 'cpu')
  assert.equal(gpu.backend, 'webgpu')
  const a = await cpu.parse(code)
  const b = await gpu.parse(code)
  assert.deepEqual(a, b)
  const got = show(b)
  for (const want of ['comment:// add two numbers', 'keyword:function', 'function:add', 'keyword:return', 'number:42', 'string:"hello"'])
    assert.ok(got.includes(want), `missing ${want} in ${JSON.stringify(got)}`)
  gpu.destroy()
})

test('empty input', async () => {
  const cpu = await createInkling({ gpu: null })
  assert.deepEqual(await cpu.parse(''), [])
})
