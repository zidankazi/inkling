// "where it's wrong", highlighted live. shiki's labels come from
// data/mistakes.ts so the page doesn't have to load shiki for this

import { LABELS } from '../src/index.ts'
import { IGNORE } from '../src/labels.ts'
import { inkling } from './model.ts'
import { glide, replay } from './motion.ts'
import SNIPPETS from './mistakes.json' with { type: 'json' }

const fig = document.getElementById('mistakes')!
const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')

const tabs = document.createElement('div')
tabs.className = 'tabs'
tabs.setAttribute('role', 'tablist')
const pre = document.createElement('pre')
const cap = document.createElement('figcaption')
cap.className = 'muted'
cap.textContent = 'Highlighted by Inkling in your browser. Underlined: where Shiki disagrees.'
fig.append(tabs, pre, cap)

async function show(i: number) {
  const s = SNIPPETS[i]!
  for (const [k, b] of [...tabs.children].entries()) b.setAttribute('aria-selected', String(k === i))
  pre.textContent = s.code
  const { tokens: t, labels } = await (await inkling).tokens(s.code)
  let html = ''
  let pos = 0
  let line = 0
  for (let k = 0; k < t.count; k++) {
    const a = t.start[k]!
    const e = t.end[k]!
    const l = labels[k]!
    const want = s.shiki[k]
    const miss = want !== undefined && want !== IGNORE && want !== l
    const cls = ((l ? `t-${LABELS[l]}` : '') + (miss ? ' miss' : '')).trim()
    const gap = s.code.slice(pos, a)
    for (let n = gap.indexOf('\n'); n !== -1; n = gap.indexOf('\n', n + 1)) line++
    html += esc(gap) + (cls ? `<span class="${cls}" style="--l:${line}">${esc(s.code.slice(a, e))}</span>` : esc(s.code.slice(a, e)))
    pos = e
  }
  pre.innerHTML = html + esc(s.code.slice(pos))
  replay(pre, 'wash', 1200)
}

SNIPPETS.forEach((s, i) => {
  const b = document.createElement('button')
  b.type = 'button'
  b.setAttribute('role', 'tab')
  b.textContent = s.name
  b.onclick = () => show(i)
  tabs.append(b)
})
// no need to compete with the demo for the gpu until you scroll here
new IntersectionObserver((seen, io) => {
  if (!seen.some((e) => e.isIntersecting)) return
  io.disconnect()
  show(0).catch(() => {})
}, { rootMargin: '400px' }).observe(fig)
pre.textContent = SNIPPETS[0]!.code
tabs.children[0]!.setAttribute('aria-selected', 'true')
glide(tabs)
