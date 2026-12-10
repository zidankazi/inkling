import { LABELS } from '../src/index.ts'
import { IGNORE } from '../src/labels.ts'
import type { Tokens } from '../src/tokenizer.ts'
import { SAMPLES, type Sample } from './samples.ts'
import './charts.ts'
import './terms.ts'
import './mistakes.ts'
import './toc.ts'
import { inkling as model } from './model.ts'
import { glide, replay } from './motion.ts'

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T
const src = $<HTMLTextAreaElement>('src')
const out = $<HTMLPreElement>('out')
const stats = $('stats')
const compare = $<HTMLButtonElement>('compare')
const miss = $('legend').querySelector<HTMLElement>('.miss')!

const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')

// null once you clear the editor: there's no language to hand shiki then
let current: Sample | null = SAMPLES[0]!
const tabs = $('tabs')
const buttons = new Map<Sample, HTMLButtonElement>()
for (const s of SAMPLES) {
  const b = document.createElement('button')
  b.type = 'button'
  b.setAttribute('role', 'tab')
  b.textContent = s.name
  if (s.unseen) {
    b.classList.add('unseen')
    b.title = 'Not in training'
  }
  b.onclick = () => pick(s)
  buttons.set(s, b)
  tabs.append(b)
}

function pick(s: Sample | null, code = s?.code ?? '') {
  current = s
  flow = !!s
  for (const [k, b] of buttons) b.setAttribute('aria-selected', String(k === s))
  compare.hidden = !s
  src.value = code
  update()
}

$('clear').addEventListener('click', () => {
  pick(null)
  src.focus()
})

// shiki only loads if you ask for the comparison
let shiki: Promise<typeof import('./teacher.ts')> | null = null
let comparing = false

// colored stretches of the text, in order
type Span = { s: number; e: number; cls: string }
let shown: { code: string; spans: Span[] } = { code: '', spans: [] }
// set when a new sample comes in, so its colors wash in top to bottom
let flow = false

function draw(code: string, spans: Span[], wash = false) {
  let html = ''
  let pos = 0
  let line = 0
  for (const { s, e, cls } of spans) {
    const gap = code.slice(pos, s)
    if (wash) for (let k = gap.indexOf('\n'); k !== -1; k = gap.indexOf('\n', k + 1)) line++
    html += esc(gap) + `<span class="${cls}"${wash ? ` style="--l:${line}"` : ''}>${esc(code.slice(s, e))}</span>`
    pos = e
  }
  // trailing text, plus a space so a final newline still takes up a line
  out.innerHTML = html + esc(code.slice(pos)) + ' '
  shown = { code, spans }
}

function render(code: string, t: Tokens, labels: ArrayLike<number>, teacher: Uint8Array | null) {
  const spans: Span[] = []
  for (let i = 0; i < t.count; i++) {
    const l = labels[i]!
    const miss = teacher && teacher[i] !== IGNORE && teacher[i] !== l
    const cls = ((l ? `t-${LABELS[l]}` : '') + (miss ? ' miss' : '')).trim()
    if (cls) spans.push({ s: t.start[i]!, e: t.end[i]!, cls })
  }
  draw(code, spans, flow)
  if (flow) replay(out, 'wash', 1200)
  flow = false
}

// the textarea's own text is invisible, so every edit redraws the copy
// underneath right away: untouched text keeps its colors, the new part is
// plain until the model gets to it
function patch(code: string) {
  const old = shown.code
  if (code === old) return
  let p = 0
  while (p < code.length && p < old.length && code[p] === old[p]) p++
  let q = 0
  while (q < code.length - p && q < old.length - p && code[code.length - 1 - q] === old[old.length - 1 - q]) q++
  const shift = code.length - old.length
  const spans: Span[] = []
  for (const sp of shown.spans) {
    if (sp.e <= p) spans.push(sp)
    else if (sp.s >= old.length - q) spans.push({ s: sp.s + shift, e: sp.e + shift, cls: sp.cls })
  }
  draw(code, spans)
}

const inkling = model.catch((e) => {
    stats.textContent = 'Couldn’t load the model'
    throw e
  })

let seq = 0
async function update() {
  const id = ++seq
  const code = src.value
  patch(code)
  const ink = await inkling
  const t0 = performance.now()
  let result
  try {
    result = await ink.tokens(code)
  } catch (e) {
    stats.textContent = 'Couldn’t highlight that'
    throw e
  }
  const { tokens, labels } = result
  const ms = performance.now() - t0
  if (id !== seq) return

  let teacher: Uint8Array | null = null
  const note = current?.unseen ? `Inkling never saw ${current.name} during training. ` : ''
  let line = `${tokens.count} tokens, ${ms < 10 ? ms.toFixed(1) : ms.toFixed(0)} ms on ${ink.backend === 'webgpu' ? 'WebGPU' : 'the CPU (no WebGPU here)'}`
  if (comparing && current) {
    shiki ??= import('./teacher.ts')
    teacher = await (await shiki).teacherLabels(code, current.lang)
    if (id !== seq) return
    let n = 0
    let agree = 0
    for (let i = 0; i < tokens.count; i++) {
      if (teacher[i] === IGNORE) continue
      n++
      if (teacher[i] === labels[i]) agree++
    }
    line = `${agree} of ${n} tokens match Shiki (${((100 * agree) / n).toFixed(1)}%).`
  }

  render(code, tokens, labels, teacher)
  miss.hidden = !teacher
  stats.textContent = code.trim() ? note + line : ''
}

src.addEventListener('input', update)
compare.addEventListener('click', () => {
  comparing = !comparing
  if (comparing) replay(out, 'reveal-miss', 4000)
  compare.setAttribute('aria-pressed', String(comparing))
  compare.textContent = comparing ? 'Stop comparing' : 'Compare with Shiki'
  update()
})

// tab inserts spaces instead of leaving the editor
src.addEventListener('keydown', (e) => {
  if (e.key !== 'Tab' || e.metaKey || e.ctrlKey) return
  e.preventDefault()
  document.execCommand('insertText', false, '  ')
})

out.parentElement!.classList.add('live')
glide(tabs)
// keep anything typed before this script ran
if (src.value) pick(null, src.value)
else pick(current)
